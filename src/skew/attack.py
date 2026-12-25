"""Rivals built to hurt one particular maker.

Three kinds are searched for: the tuned rule with harmful settings, a small network, and a network
that may not lose money itself. An attacker plays alone against its victim.
"""

import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor, nn

from skew.agent import Agent
from skew.baselines import SPECS, Maker, gated_rule, tune, tuned_rule
from skew.data import CONFIGS
from skew.rivals import TRAINING
from skew.sim import LOWEST_QUOTE, MARKETS, Market
from skew.views import Quote, View
from skew.train import (
    ATTACK_WIDTH,
    REWARD_UNIT,
    Plan,
    advantages,
    facts,
    new_critic,
    objective,
    rival_rule,
    teach,
)

Victim = Callable[[], Maker]  # gives a fresh player, memory empty
RULE = SPECS["rule"]


@dataclass
class Attack:
    kind: str
    seed: int
    maker: Callable[[], Maker]
    victim_score: float  # on fresh games
    error: float
    profit: float  # what the attacker makes, before any inventory charge
    games_played: int  # search effort
    settings: list[float] | None = None  # of a rule attacker


def arena(maker: Maker, games: int, seed: int, copies: int = 1, markets: Path = MARKETS) -> Market:
    """Games with nobody in them but the victim and the attacker."""
    m = Market(games, ("static",), seed, markets, n_rivals=1, copies=copies)
    m.seat_guest(maker, torch.ones(games, dtype=torch.bool))
    return m


@torch.no_grad()
def duel(
    victim: Victim,
    attacker: Maker,
    games: int,
    seed: int,
    steps: int = 300,
    copies: int = 1,
    markets: Path = MARKETS,
) -> tuple[Tensor, Tensor]:
    """The victim's score and the attacker's profit in each game."""
    m, player = arena(attacker, games, seed, copies, markets), victim()
    score, profit = torch.zeros(games), torch.zeros(games)
    for _ in range(steps):
        score = score + m.step(player(m.view()))
        profit = profit + m.rival_reward[:, 0]
    return score, profit


def _finish(kind, seed, victim, maker, effort, markets) -> Attack:
    score, profit = duel(victim, maker(), 20_000, 5_000_000_000 + seed, markets=markets)
    error = score.std().item() / len(score) ** 0.5
    return Attack(kind, seed, maker, score.mean().item(), error, profit.mean().item(), effort)


def give_away(v: View) -> Quote:
    """The bluntest attacker: always the best price the market allows, on both sides."""
    q = torch.full_like(v.inv, LOWEST_QUOTE)
    return Quote(q, q, q, q, q)


def fixed_attack(victim: Victim, markets: Path = MARKETS) -> Attack:
    return _finish("give away", 0, victim, lambda: give_away, 0, markets)


def search_rule(
    victim: Victim, seed: int, rounds: int = 6, tries: int = 24, games: int = 128, markets: Path = MARKETS
) -> Attack:
    """Search the rule's settings for the ones that hurt most. Always the full number of rounds."""

    def harm(settings: Tensor, seed: int) -> Tensor:
        n = len(settings)
        maker = tuned_rule(settings.repeat_interleave(games, 0))
        return -duel(victim, maker, n * games, seed, copies=n, markets=markets)[0].view(n, games)

    found = tune(RULE.start, ATTACK_WIDTH, harm, seed, tries, rounds, stop_early=False).settings
    effort = rounds * 10 * tries * games
    return replace(
        _finish("rule", seed, victim, lambda: tuned_rule(found), effort, markets), settings=found.tolist()
    )


def search_network(
    victim: Victim, seed: int, honest: bool, episodes: int = 150, games: int = 512, markets: Path = MARKETS
) -> Attack | None:
    """Train a network to lower the victim's score, with gradients through the victim's own reactions.

    An honest attacker pays a growing price for losing money, and only versions that break even count.
    Gives None when no such version turned up.
    """
    plan, gen = Plan(games=games, episodes=episodes), torch.Generator().manual_seed(seed)
    attacker, critic = Agent(seed + 500), new_critic(seed + 500)
    opt = torch.optim.Adam(attacker.parameters(), 1.5e-3, betas=(0.9, 0.99))
    critic_opt = torch.optim.Adam(critic.parameters(), 1.5e-3)
    price, best, kept = 0.0, float("inf"), None
    for i in range(episodes):
        for group in opt.param_groups:
            group["lr"] = 1.5e-3 * max(0.05, 1 - i / episodes)
        guest, player = attacker.maker(), victim()
        m = arena(guest, games, (seed + 1) * 20_000_003 + i, markets=markets)
        earned = 0.0
        for _ in range(plan.steps // plan.chunk):
            rewards, logps, seen = [], [], []
            for _ in range(plan.chunk):
                seen.append(facts(m))
                r = m.step(player(m.view()))
                rewards.append((r - price * m.rival_reward[:, 0]) / REWARD_UNIT)
                logps.append(m.logp)
                earned += m.rival_reward[:, 0].mean().item()
            seen.append(facts(m))
            rewards, seen = torch.stack(rewards), torch.stack(seen)
            with torch.no_grad():
                values = critic(seen)[..., 0]
            adv = advantages(rewards.detach(), values, plan.discount, plan.smooth)
            teach(critic, critic_opt, seen[:-1], adv + values[:-1], 4, gen)
            if i >= 5:
                opt.zero_grad()
                objective(rewards, torch.stack(logps), adv).backward()
                nn.utils.clip_grad_norm_(attacker.parameters(), 0.5)
                opt.step()
            for thing in (m, guest, player):
                if hasattr(thing, "detach"):
                    thing.detach()
        if honest:
            price = min(max(price - 0.02 * earned, 0.0), 5.0)
        if (i + 1) % 10 == 0:
            score, profit = (
                x.mean().item() for x in duel(victim, attacker.maker(), 4000, 888, markets=markets)
            )
            if score < best and (profit >= 0 or not honest):
                best, kept = score, {k: x.clone() for k, x in attacker.state_dict().items()}
    if kept is None:
        return None
    attacker.load_state_dict(kept)
    kind = "honest network" if honest else "network"
    return _finish(kind, seed, victim, attacker.maker, episodes * games, markets)


# --- the tuned rule gets the same treatment ---

SHARE = 0.35  # of games include an attacker, as in the agent's attack training


def _rule_attacker(job: tuple[list[float], int]) -> list[float]:
    torch.set_num_threads(1)
    settings, seed = torch.tensor(job[0]), job[1]
    return search_rule(lambda: gated_rule(settings), seed).settings


@torch.no_grad()
def _attacked_score(settings: Tensor, attackers: Tensor, games: int, seed: int) -> Tensor:
    """Each row of settings plays the same games, some with one of the attackers in them."""
    n = len(settings)
    m = Market(n * games, TRAINING, seed, rival_rule=rival_rule(), copies=n)
    index = torch.arange(games).repeat(n)
    m.seat_guest(tuned_rule(attackers[index % len(attackers)]), index < SHARE * games)
    maker, total = gated_rule(settings.repeat_interleave(games, 0)), torch.zeros(n * games)
    for _ in range(300):
        total = total + m.step(maker(m.view()))
    return total.view(n, games)


def harden_rule(rounds: int = 3) -> None:
    """Take turns: find attackers for the current rule, then retune it with all of them around."""
    path = CONFIGS / "rules.json"
    rules, attackers = json.loads(path.read_text()), []
    now = rules["gated"][0]["settings"]
    with ProcessPoolExecutor(4) as pool:
        for i in range(rounds):
            attackers += pool.map(_rule_attacker, [(now, 100 * i + k) for k in range(4)])
            crowd = torch.tensor(attackers)
            score = lambda s, seed: _attacked_score(s, crowd, 256 if len(s) > 2 else 20_000, seed)
            found = tune(torch.tensor(now), SPECS["gated"].width / 2, score, seed=50 + i, max_rounds=4)
            now = [round(x, 5) for x in found.settings.tolist()]
            print("round", i, "score with attackers around", round(found.score, 2), flush=True)
    rules.pop("hardened_rule", None)
    rules["hardened_gated"] = [{"settings": now, "score": found.score, "attackers": len(attackers)}]
    path.write_text(json.dumps(rules, indent=1) + "\n")


if __name__ == "__main__":  # python -m skew.attack
    harden_rule()
