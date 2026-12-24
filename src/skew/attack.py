"""Rivals built to hurt one particular maker.

Three kinds are searched for: the tuned rule with harmful settings, a small network, and a network
that may not lose money itself. An attacker plays alone against its victim.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from skew.agent import Agent
from skew.baselines import SPECS, Maker, tune, tuned_rule
from skew.sim import Market
from skew.train import ATTACK_WIDTH, REWARD_UNIT, Plan, advantages, facts, new_critic, teach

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


def arena(maker: Maker, games: int, seed: int, copies: int = 1) -> Market:
    """Games with nobody in them but the victim and the attacker."""
    m = Market(games, ("static",), seed, n_rivals=1, copies=copies)
    m.seat_guest(maker, torch.ones(games, dtype=torch.bool))
    return m


@torch.no_grad()
def duel(victim: Victim, attacker: Maker, games: int, seed: int, steps: int = 300, copies: int = 1):
    """The victim's score and the attacker's profit in each game."""
    m, player = arena(attacker, games, seed, copies), victim()
    score, profit = torch.zeros(games), torch.zeros(games)
    for _ in range(steps):
        score = score + m.step(player(m.view()))
        profit = profit + m.rival_reward[:, 0]
    return score, profit


def _finish(kind: str, seed: int, victim: Victim, maker: Callable[[], Maker], effort: int) -> Attack:
    score, profit = duel(victim, maker(), 20_000, 5_000_000_000 + seed)
    error = score.std().item() / len(score) ** 0.5
    return Attack(kind, seed, maker, score.mean().item(), error, profit.mean().item(), effort)


def search_rule(victim: Victim, seed: int, rounds: int = 6, tries: int = 24, games: int = 128) -> Attack:
    """Search the rule's settings for the ones that hurt most. Always the full number of rounds."""

    def harm(settings: Tensor, seed: int) -> Tensor:
        n = len(settings)
        maker = tuned_rule(settings.repeat_interleave(games, 0))
        return -duel(victim, maker, n * games, seed, copies=n)[0].view(n, games)

    found = tune(RULE.start, ATTACK_WIDTH, harm, seed, tries, rounds, stop_early=False).settings
    effort = rounds * 10 * tries * games
    return _finish("rule", seed, victim, lambda: tuned_rule(found), effort)


def search_network(victim: Victim, seed: int, honest: bool, episodes: int = 150, games: int = 512) -> Attack:
    """Train a network to lower the victim's score, with gradients through the victim's own reactions.

    An honest attacker pays a growing price for losing money, and only versions that break even count.
    """
    plan, gen = Plan(games=games, episodes=episodes), torch.Generator().manual_seed(seed)
    attacker, critic = Agent(seed + 500), new_critic(seed + 500)
    opt = torch.optim.Adam(attacker.parameters(), 1.5e-3, betas=(0.9, 0.99))
    critic_opt = torch.optim.Adam(critic.parameters(), 1.5e-3)
    price, best, kept = 0.0, float("inf"), attacker.state_dict()
    for i in range(episodes):
        for group in opt.param_groups:
            group["lr"] = 1.5e-3 * max(0.05, 1 - i / episodes)
        guest, player = attacker.maker(), victim()
        m = arena(guest, games, (seed + 1) * 20_000_003 + i)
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
                adv = adv - adv.mean(1, keepdim=True)
                adv = adv.clamp(-5 * adv.std(), 5 * adv.std())
                opt.zero_grad()
                (rewards + torch.stack(logps) * adv).mean().backward()
                nn.utils.clip_grad_norm_(attacker.parameters(), 0.5)
                opt.step()
            for thing in (m, guest, player):
                if hasattr(thing, "detach"):
                    thing.detach()
        if honest:
            price = min(max(price - 0.02 * earned, 0.0), 5.0)
        if (i + 1) % 10 == 0:
            score, profit = (x.mean().item() for x in duel(victim, attacker.maker(), 4000, 888))
            if score < best and (profit >= 0 or not honest):
                best, kept = score, {k: x.clone() for k, x in attacker.state_dict().items()}
    attacker.load_state_dict(kept)
    kind = "honest network" if honest else "network"
    return _finish(kind, seed, victim, attacker.maker, episodes * games)
