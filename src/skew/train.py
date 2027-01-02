"""Train the agent in the simulated market, on recorded markets, or on both in turns.

The simulator is differentiable, so each reward gives an exact gradient for the quotes behind it.
Random events (who trades, who is picked off) use the score-function method. A critic that sees
hidden facts judges the future. It exists only here: the agent never sees what it sees.

    python -m skew.train agents/name.pt '{"seed": 1, "episodes": 300}'
    python -m skew.train recipe SEED FOLDER
"""

import copy
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch import Tensor, nn

from skew.agent import Agent, at_inventory, load, market_inputs, save
from skew.baselines import SPECS, tuned_rule
from skew.data import CONFIGS
from skew.real_agent import Practice
from skew.retired import RETIRED
from skew.rivals import RIVALS, TRAINING
from skew.sim import DEALERS, Market, play
from skew.views import CAP, Quote, View

REWARD_UNIT = 0.3  # keeps rewards near size 1
# random generated rivals were tried and added nothing, so the agent trains without them
POOL = (*(r for r in TRAINING if r != "generated"), *RETIRED)
RIVALS.update(RETIRED)
HARD = 0.25  # share of training games with larger price jumps than on the coin they come from
KINDS = sorted(c.__name__ for c in RIVALS.values())
MAX_ROLLBACKS = 3
ATTACK_WIDTH = 1.5 * SPECS["rule"].width  # attackers look further afield than makers do
EVOLVE_EVERY = 8  # episodes
NORMAL_LOSS = 0.05  # attack training may cost this share of the normal score, and no more


class Diverged(RuntimeError):
    """Training collapsed too many times."""


@dataclass(frozen=True)
class Plan:
    seed: int = 0
    episodes: int = 250
    games: int = 640
    steps: int = 320
    chunk: int = 40  # steps between updates, and how far exact gradients reach
    discount: float = 0.985
    smooth: float = 0.95
    lr: float = 1.5e-3
    critic_first: int = 15  # episodes in which only the critic learns
    checks: int = 20
    memory: bool = True
    hidden: bool = True
    blind: tuple[str, ...] = ()  # groups of real-market inputs to hide from the agent
    rivals: tuple[str, ...] = POOL
    attack_share: float = 0.0  # share of games that include an attacker
    hard: float = HARD
    networks: tuple[str, ...] = ()  # saved attackers that get half of the attackers' games
    known: str | None = None  # a file of settings for rule attackers that never leave the population
    begin: str | None = None  # carry on from this saved agent
    sim: bool = True  # practise in the simulator
    real: bool = False  # practise on recorded markets, in turns with the simulator
    windows: int = 640  # recorded windows in one step


@dataclass
class Rollout:
    rewards: Tensor  # [step, game], with gradients
    logps: Tensor  # of random events and yes/no choices
    values: Tensor  # [step + 1, game]
    facts: Tensor  # [step + 1, game, fact]
    features: Tensor
    state: Tensor | None


class Crowd:
    """One guest made of several: a maker for all games, except stretches that networks play."""

    def __init__(self, maker, players: list, begin: int, each: int):
        self.maker, self.players, self.begin, self.each = maker, players, begin, each

    def __call__(self, v: View) -> Quote:
        parts = [self.maker(v)]
        for k, player in enumerate(self.players):
            a = self.begin + k * self.each
            parts.append(player(View(*(getattr(v, f.name)[a : a + self.each] for f in fields(View)))))
        end = self.begin + len(self.players) * self.each
        merge = lambda name: torch.cat(
            [getattr(parts[0], name)[: self.begin]]
            + [getattr(p, name) for p in parts[1:]]
            + [getattr(parts[0], name)[end:]]
        )
        return Quote(*(merge(f.name) for f in fields(Quote)))

    def detach(self) -> None:
        for player in self.players:
            player.detach()


class Population:
    """Attackers that evolve during training. Each is a row of settings for the tuned rule.
    `known` rows and saved networks may join them. Those stay as they are."""

    def __init__(self, gen: torch.Generator, size: int = 48, networks: list[Agent] = (), known=None):
        self.gen, self.size, self.networks = gen, size, networks
        self.start, self.width = SPECS["rule"].start, ATTACK_WIDTH
        self.known = torch.zeros(0, len(self.start)) if known is None else known
        if len(self.known) > size // 2:
            raise ValueError("known attackers would crowd out the evolving ones")
        self.rows = torch.cat([self.known, self._fresh(size - len(self.known))])
        self._forget()

    def _fresh(self, n: int) -> Tensor:
        return self.start + self.width * torch.randn(n, len(self.start), generator=self.gen)

    def _forget(self) -> None:
        self.harm, self.met = torch.zeros(self.size), torch.zeros(self.size)

    def join(self, m: Market, share: float) -> None:
        attacked = round(share * m.games)
        each = attacked // 2 // len(self.networks) if self.networks else 0
        self.evolving = attacked - each * len(self.networks)  # the first games are theirs
        self.who = torch.randint(self.size, (m.games,), generator=self.gen)
        players = [n.maker() for n in self.networks]
        crowd = Crowd(tuned_rule(self.rows[self.who]), players, self.evolving, each)
        m.seat_guest(crowd, torch.arange(m.games) < attacked)

    def record(self, m: Market, score: Tensor) -> None:
        who = self.who[: self.evolving]
        self.harm.index_add_(0, who, -score[: self.evolving])
        self.met.index_add_(0, who, torch.ones(len(who)))

    def evolve(self) -> None:
        """The most harmful quarter stays, half are changed copies of it, a quarter are new."""
        q = self.size // 4
        harm = torch.where(self.met > 0, self.harm / self.met.clamp(min=1), -torch.inf)
        top = self.rows[harm.topk(q).indices]
        parents = top[torch.randint(q, (2 * q,), generator=self.gen)]
        changed = parents + 0.3 * self.width * torch.randn(parents.shape, generator=self.gen)
        self.rows = torch.cat([self.known, top, changed, self._fresh(self.size - 3 * q)])[: self.size]
        self._forget()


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
    return torch.cat(
        [market_inputs(v), torch.stack(one, 1), own, *rivals, seats, m.guest_seat[:, None], lasting_facts(m)],
        1,
    )


FACTS = 16 + 17 + 2 + 4 * (DEALERS - 1) + len(KINDS) + 1 + 5


def rollout(agent, critic, m: Market, state, plan: Plan) -> Rollout:
    rewards, logps, seen, features = [], [], [], []
    for _ in range(plan.chunk):
        seen.append(facts(m))
        v = m.view()
        table, state, y = agent(market_inputs(v), state)
        rewards.append(m.step(at_inventory(table, v.inv)) / REWARD_UNIT)
        logps.append(m.logp)
        features.append(y)
    seen.append(facts(m))
    seen = torch.stack(seen)
    with torch.no_grad():
        values = critic(seen)[..., 0]
    return Rollout(torch.stack(rewards), torch.stack(logps), values, seen, torch.stack(features), state)


def advantages(rewards: Tensor, values: Tensor, discount: float, smooth: float) -> Tensor:
    out, g = torch.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        g = rewards[t] + discount * values[t + 1] - values[t] + discount * smooth * g
        out[t] = g
    return out


def objective(rewards: Tensor, logps: Tensor, adv: Tensor) -> Tensor:
    """Its gradient is the gradient of the average reward per step."""
    adv = adv - adv.mean(1, keepdim=True)
    adv = adv.clamp(-5 * adv.std(), 5 * adv.std())
    return (rewards + logps * adv).mean()


def new_critic(seed: int) -> nn.Sequential:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        layers = [nn.Linear(FACTS, 160), nn.Tanh(), nn.Linear(160, 160), nn.Tanh(), nn.Linear(160, 1)]
        return nn.Sequential(*layers)


def teach(critic, opt, seen: Tensor, target: Tensor, batches: int, gen) -> None:
    x, y = seen.flatten(0, 1), target.flatten()
    for ix in torch.randperm(len(y), generator=gen).chunk(batches):
        loss = ((critic(x[ix])[:, 0] - y[ix]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def check(agent: Agent, plan: Plan, rule: Tensor) -> float:
    """Score on training rivals, always on the same games."""
    return play(agent.maker(), 8000, plan.rivals, seed=777, rival_rule=rule, hard=plan.hard).mean().item()


class Arena:
    """Practice in the simulator, one episode at a time."""

    def __init__(self, plan: Plan, agent: Agent, gen: torch.Generator):
        self.plan, self.gen, self.rule = plan, gen, rival_rule()
        networks = [load(Path(p)).requires_grad_(False) for p in plan.networks]
        known = torch.tensor(json.loads(Path(plan.known).read_text())) if plan.known else None
        self.attackers = Population(gen, networks=networks, known=known) if plan.attack_share else None
        self.critic = new_critic(plan.seed)
        with torch.random.fork_rng():
            torch.manual_seed(plan.seed)
            self.guess = nn.Linear(agent.out.in_features, 5) if agent.config["hidden"] else None
        self.params = [*agent.parameters(), *(self.guess.parameters() if self.guess else [])]
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), 1.5e-3)

    def episode(self, i: int, agent: Agent, opt, between: Callable[[], None]) -> None:
        """Play one set of games, updating as it goes. `between` runs after every update."""
        plan, attackers = self.plan, self.attackers
        seed = (plan.seed + 1) * 10_000_019 + i
        m = Market(plan.games, plan.rivals, seed=seed, rival_rule=self.rule, hard=plan.hard)
        state, hidden, earned = None, lasting_facts(m), torch.zeros(plan.games)
        if attackers:
            attackers.join(m, plan.attack_share)
        for _ in range(plan.steps // plan.chunk):
            r = rollout(agent, self.critic, m, state, plan)
            adv = advantages(r.rewards.detach(), r.values, plan.discount, plan.smooth)
            batches = 8 if i < plan.critic_first else 4
            teach(self.critic, self.critic_opt, r.facts[:-1], adv + r.values[:-1], batches, self.gen)
            if i >= plan.critic_first:
                loss = -objective(r.rewards, r.logps, adv)
                if self.guess:
                    loss = loss + 0.005 * ((self.guess(r.features) - hidden) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                opt.step()
            earned += r.rewards.detach().sum(0)
            m.detach()
            state = None if r.state is None else r.state.detach()
            between()
        if attackers:
            attackers.record(m, earned)
            if (i + 1) % EVOLVE_EVERY == 0:
                attackers.evolve()


def _sound(score: float, best: float) -> bool:
    """False after a collapse, and for "not a number"."""
    return score > best - max(3.0, 0.25 * abs(best))


def train(plan: Plan, path: Path) -> Agent:
    """Train one agent and save the version that scored best on its own training grounds."""
    if not (plan.sim or plan.real):
        raise ValueError("nowhere to practise")
    gen = torch.Generator().manual_seed(plan.seed)
    fresh = lambda: Agent(plan.seed, plan.memory, plan.hidden, real=plan.real, blind=plan.blind)
    agent = load(Path(plan.begin)).train() if plan.begin else fresh()
    if plan.real and not agent.config["real"]:
        raise ValueError("this agent has no inputs for real markets")
    arena = Arena(plan, agent, gen) if plan.sim else None
    practice = Practice.from_disk(torch.Generator().manual_seed(plan.seed + 1), plan) if plan.real else None
    slow = 1.0  # shrinks after a collapse
    adam = lambda params: torch.optim.Adam(params, plan.lr, betas=(0.9, 0.99))
    # each training ground has its own optimiser, because their gradients differ in size
    new_opts = lambda: (adam(arena.params if arena else agent.parameters()), adam(agent.parameters()))
    opts = new_opts()
    best, tops, kept, rollbacks, began = -float("inf"), {}, None, 0, time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path.with_suffix(".jsonl"), "w")

    def note(**row):
        print(path.stem, json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    note(plan=asdict(plan))
    every, chunks = max(1, plan.episodes // plan.checks), plan.steps // plan.chunk

    def measure() -> dict[str, float]:
        scores = {"score": check(agent, plan, arena.rule)} if arena else {}
        return scores | ({"real": practice.check(agent)} if practice else {})

    if plan.begin:  # what later versions may lose is counted from here
        tops = kept_scores = measure()
        best, kept = sum(tops.values()), copy.deepcopy(agent.state_dict())
        note(episode=0, **{k: round(x, 2) for k, x in tops.items()})
    for i in range(plan.episodes):
        for opt in opts:
            for group in opt.param_groups:
                group["lr"] = slow * plan.lr * max(0.05, 1 - i / plan.episodes)
        between = (lambda: practice.step(agent, opts[1])) if practice else (lambda: None)
        if arena:
            arena.episode(i, agent, opts[0], between)
        else:
            for _ in range(chunks):
                between()
        if (i + 1) % every == 0:
            scores = measure()
            minutes = round((time.monotonic() - began) / 60, 1)
            note(episode=i + 1, minutes=minutes, **{k: round(x, 2) for k, x in scores.items()})
            score = sum(scores.values())
            sound = all(_sound(x, tops.get(k, -float("inf"))) for k, x in scores.items())
            attacked = arena and arena.attackers
            if sound and (score > best or (attacked and score >= best - NORMAL_LOSS * abs(best))):
                best, kept, kept_scores = max(best, score), copy.deepcopy(agent.state_dict()), scores
            elif not sound:
                rollbacks += 1
                note(went_back_to=round(best, 2), rollbacks=rollbacks, why="went back after a collapse")
                if rollbacks == MAX_ROLLBACKS:
                    log.close()
                    raise Diverged(f"{path.stem} collapsed {rollbacks} times")
                if kept is None:
                    raise Diverged(f"{path.stem} never produced a score")
                agent.load_state_dict(kept)
                slow, opts = slow / 2, new_opts()
            if sound:
                tops = {k: max(x, tops.get(k, x)) for k, x in scores.items()}
    agent.load_state_dict(kept)
    save(agent, path)
    note(done=True, kept={k: round(x, 2) for k, x in kept_scores.items()})
    log.close()
    return agent


def follow_recipe(seed: int, folder: Path) -> None:
    """A final agent, trained the locked way: first against ordinary rivals, then attackers too."""
    recipe = json.loads((CONFIGS / "recipe.json").read_text())
    base, final = folder / f"base_{seed}.pt", folder / f"final_{seed}.pt"
    train(Plan(seed=seed, **recipe["base"]), base)
    networks = tuple(str(p) for p in sorted((CONFIGS.parent / "attackers").glob("*.pt")))
    seed += recipe["attack_seed_offset"]
    train(Plan(seed=seed, begin=str(base), networks=networks, **recipe["attack"]), final)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    match sys.argv[1:]:
        case ["recipe", seed, folder]:
            follow_recipe(int(seed), Path(folder))
        case [path, settings]:
            settings = json.loads(settings)
            if "rivals" in settings:
                settings["rivals"] = tuple(settings["rivals"])
            train(Plan(**settings), Path(path))
        case _:
            sys.exit(__doc__)
