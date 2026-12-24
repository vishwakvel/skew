"""Train the agent inside the simulated market.

The simulator is differentiable, so each reward gives an exact gradient for the quotes behind it.
Random events (who trades, who is picked off) use the score-function method. A critic that sees
hidden facts judges the future. It exists only here: the agent never sees what it sees.

With `jiggle` above 0, quotes get small random changes and everything after the current step is
judged through those, so rivals that react suddenly are learned from as well.

    python -m skew.train agents/name.pt '{"seed": 1, "episodes": 300}'
"""

import copy
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn

from skew.agent import Agent, at_inventory, market_inputs, save
from skew.data import CONFIGS
from skew.rivals import RIVALS, TRAINING
from skew.sim import DEALERS, Market, play
from skew.views import CAP

REWARD_UNIT = 0.3  # keeps rewards near size 1
KINDS = sorted(c.__name__ for c in RIVALS.values())
MAX_ROLLBACKS = 3


class Diverged(RuntimeError):
    """Training collapsed too many times."""


@dataclass(frozen=True)
class Plan:
    seed: int = 0
    episodes: int = 300
    games: int = 640
    steps: int = 320
    chunk: int = 40  # steps between updates, and how far exact gradients reach
    discount: float = 0.985
    smooth: float = 0.95
    lr: float = 1.5e-3
    jiggle: float = 0.0
    critic_first: int = 15  # episodes in which only the critic learns
    checks: int = 20
    memory: bool = True
    hidden: bool = True
    rivals: tuple[str, ...] = TRAINING


@dataclass
class Rollout:
    rewards: Tensor  # [step, game], with gradients
    logps: Tensor  # of random events and yes/no choices
    nudges: Tensor  # of the random quote changes
    values: Tensor  # [step + 1, game]
    facts: Tensor  # [step + 1, game, fact]
    features: Tensor
    state: Tensor | None


def rival_rule() -> Tensor:
    return torch.tensor(json.loads((CONFIGS / "rules.json").read_text())["rival_rule"])


def lasting_facts(m: Market) -> Tensor:
    """Hidden settings of each game, which the memory is nudged to work out."""
    return torch.stack(
        [3 * (m.arrive - 0.7), (m.picky - 8) / 4, m.vol - 1.5, 8 * m.jump_chance - 0.3, 3 * m.impact - 1], 1
    )


@torch.no_grad()
def facts(m: Market) -> Tensor:
    """Everything the critic sees, hidden facts included."""
    v, inv = m.view(), m.inv[:, 0] / CAP
    signal = m.informed * m.drift
    one = [
        *(inv, inv**2, inv.abs(), v.share, v.won, 5 * m.leave, m.jump_size - 1, m.jump_start, m.push),
        *(20 * m.charge * inv**2, 100 * (m.persist - 0.95), 5 * signal, 5 * signal * inv),
        *(m.informed * m.one_sided, m.informed * inv, m.noise - 1.5, 5 * m.jump_chance * m.jump_size),
    ]
    rivals = [m.inv[:, 1:] / CAP, m.present[:, 1:].float(), 2 * (m.mine[:, 1:].clamp(max=2) - 0.7).flatten(1)]
    seats = torch.zeros(m.games, len(KINDS))
    for seat, rival in m.rivals:
        seats[:, KINDS.index(type(rival).__name__)] = (seat & m.present[:, 1:]).sum(1).float()
    own = 2 * (v.mine.clamp(max=2) - 0.7)
    return torch.cat([market_inputs(v), torch.stack(one, 1), own, *rivals, seats, lasting_facts(m)], 1)


FACTS = 16 + 17 + 2 + 4 * (DEALERS - 1) + len(KINDS) + 5


def rollout(agent, critic, m: Market, state, plan: Plan, gen: torch.Generator) -> Rollout:
    rewards, logps, nudges, seen, features = [], [], [], [], []
    for _ in range(plan.chunk):
        seen.append(facts(m))
        v = m.view()
        table, state, y = agent(market_inputs(v), state)
        q, nudge = at_inventory(table, v.inv), torch.zeros(m.games)
        if plan.jiggle:
            noise = plan.jiggle * torch.randn(2, m.games, generator=gen)
            ask, bid = q.ask + noise[0], q.bid + noise[1]
            for played, meant in ((ask, q.ask), (bid, q.bid)):
                nudge = nudge - ((played.detach() - meant) / plan.jiggle) ** 2 / 2
            q = replace(q, ask=ask, bid=bid)
        rewards.append(m.step(q) / REWARD_UNIT)
        if plan.jiggle:  # the future is credited to the random change, so it must not flow back as well
            logps.append(m.logp_switch)
            m.detach()
        else:
            logps.append(m.logp)
        nudges.append(nudge)
        features.append(y)
    seen.append(facts(m))
    seen = torch.stack(seen)
    with torch.no_grad():
        values = critic(seen)[..., 0]
    rewards, logps, nudges, features = map(torch.stack, (rewards, logps, nudges, features))
    return Rollout(rewards, logps, nudges, values, seen, features, state)


def advantages(rewards: Tensor, values: Tensor, discount: float, smooth: float) -> Tensor:
    out, g = torch.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + discount * values[t + 1] - values[t] + discount * smooth * g
        out[t] = g
    return out


def objective(r: Rollout, plan: Plan, adv: Tensor | None = None) -> Tensor:
    """Its gradient is the gradient of the average reward per step."""
    if adv is None:
        adv = advantages(r.rewards.detach(), r.values, plan.discount, plan.smooth)

    def centred(x):
        x = x - x.mean(1, keepdim=True)
        return x.clamp(-5 * x.std(), 5 * x.std())

    total = r.rewards + r.logps * centred(adv)
    if plan.jiggle:  # this step's reward already has its exact gradient in the quotes
        total = total + r.nudges * centred(adv - r.rewards.detach())
    return total.mean()


def _teach(critic, opt, r: Rollout, target: Tensor, batches: int, gen) -> None:
    x, y = r.facts[:-1].flatten(0, 1), target.flatten()
    for ix in torch.randperm(len(y), generator=gen).chunk(batches):
        loss = ((critic(x[ix])[:, 0] - y[ix]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def check(agent: Agent, plan: Plan, rule: Tensor) -> float:
    """Score on training rivals, always on the same games."""
    return play(agent.maker(), 8000, plan.rivals, seed=777, rival_rule=rule).mean().item()


def train(plan: Plan, path: Path) -> Agent:
    """Train one agent and save the version that scored best against training rivals."""
    gen, rule = torch.Generator().manual_seed(plan.seed), rival_rule()
    agent = Agent(plan.seed, plan.memory, plan.hidden)
    with torch.random.fork_rng():
        torch.manual_seed(plan.seed)
        layers = [nn.Linear(FACTS, 160), nn.Tanh(), nn.Linear(160, 160), nn.Tanh(), nn.Linear(160, 1)]
        critic = nn.Sequential(*layers)
        guess = nn.Linear(agent.out.in_features, 5) if plan.hidden else None
    params = [*agent.parameters(), *(guess.parameters() if guess else [])]
    slow = 1.0  # shrinks after a collapse
    new_opt = lambda: torch.optim.Adam(params, plan.lr, betas=(0.9, 0.99))
    opt, critic_opt = new_opt(), torch.optim.Adam(critic.parameters(), 1.5e-3)
    best, kept, rollbacks, began = -float("inf"), None, 0, time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path.with_suffix(".jsonl"), "w")

    def note(**row):
        print(path.stem, json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    note(plan=asdict(plan))
    every = max(1, plan.episodes // plan.checks)
    for i in range(plan.episodes):
        for group in opt.param_groups:
            group["lr"] = slow * plan.lr * max(0.05, 1 - i / plan.episodes)
        m = Market(plan.games, plan.rivals, seed=(plan.seed + 1) * 10_000_019 + i, rival_rule=rule)
        state, hidden = None, lasting_facts(m)
        for _ in range(plan.steps // plan.chunk):
            r = rollout(agent, critic, m, state, plan, gen)
            adv = advantages(r.rewards.detach(), r.values, plan.discount, plan.smooth)
            _teach(critic, critic_opt, r, adv + r.values[:-1], 8 if i < plan.critic_first else 4, gen)
            if i >= plan.critic_first:
                loss = -objective(r, plan, adv)
                if guess:
                    loss = loss + 0.005 * ((guess(r.features) - hidden) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
            m.detach()
            state = None if r.state is None else r.state.detach()
        if (i + 1) % every == 0:
            score = check(agent, plan, rule)
            note(episode=i + 1, minutes=round((time.monotonic() - began) / 60, 1), score=round(score, 2))
            if score > best:
                best, kept = score, copy.deepcopy(agent.state_dict())
            elif not score > best - max(3.0, 0.25 * abs(best)):  # also true for "not a number"
                rollbacks += 1
                note(went_back_to=round(best, 2), rollbacks=rollbacks, why="went back after a collapse")
                if rollbacks == MAX_ROLLBACKS:
                    log.close()
                    raise Diverged(f"{path.stem} collapsed {rollbacks} times")
                if kept is None:
                    raise Diverged(f"{path.stem} never produced a score")
                agent.load_state_dict(kept)
                slow, opt = slow / 2, new_opt()
    agent.load_state_dict(kept)
    save(agent, path)
    note(done=True, best=round(best, 2))
    log.close()
    return agent


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    settings = json.loads(sys.argv[2])
    if "rivals" in settings:
        settings["rivals"] = tuple(settings["rivals"])
    torch.set_num_threads(2)
    train(Plan(**settings), Path(sys.argv[1]))
