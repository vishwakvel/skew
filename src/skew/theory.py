"""A two-dealer game small enough to solve exactly, used to check that learning works.

Each step at most one customer arrives and picks a dealer by price, or walks away. Every trade
moves the price against whoever made it. A strategy is an ask and a bid distance for each pair
of inventories, indexed [ours, rival's].
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARRIVE, PICKY, IMPACT, CHARGE, CAP, DISCOUNT = 0.35, 8.0, 0.2, 0.01, 4, 0.98
LEAVE = np.exp(-PICKY * 1.5)
LOW, HIGH = -3.0, 6.0
N = 2 * CAP + 1
INV = np.arange(-CAP, CAP + 1)
OURS, THEIRS = np.repeat(INV[:, None], N, 1), np.repeat(INV[None], N, 0)
FLAT = (CAP, CAP)


@dataclass(frozen=True)
class Strategy:
    ask: np.ndarray
    bid: np.ndarray


def arrivals(ours, theirs, we_can, they_can) -> list:
    """Chance that a customer on one side comes and picks us, and picks the rival."""
    a, b = np.exp(-PICKY * ours) * we_can, np.exp(-PICKY * theirs) * they_can
    total = LEAVE + a + b
    return [ARRIVE * a / total, ARRIVE * b / total]


def _shift(v: np.ndarray, ours: int, theirs: int) -> np.ndarray:
    """Value after inventories change; edge states repeat, but are never reached."""
    i, j = np.clip(OURS + ours, -CAP, CAP) + CAP, np.clip(THEIRS + theirs, -CAP, CAP) + CAP
    return v[i, j]


def _sides(us_ask, us_bid, rival: Strategy):
    """For each side: our quote, the rival's, who can trade, and the direction of our inventory."""
    yield us_ask, rival.ask.T, OURS > -CAP, THEIRS > -CAP, -1
    yield us_bid, rival.bid.T, OURS < CAP, THEIRS < CAP, +1


def _values(us: Strategy, rival: Strategy) -> np.ndarray:
    """Exact value of every state, by solving the linear equations."""
    index = np.arange(N * N).reshape(N, N)
    reward, moves = -CHARGE * OURS**2.0, np.eye(N * N)
    for ours, theirs, we, they, d in _sides(us.ask, us.bid, rival):
        mine, other = arrivals(ours, theirs, we, they)
        # a sale (d=-1) pushes the price up by IMPACT, a purchase pushes it down
        reward = reward + mine * (ours - d * IMPACT * (OURS + d)) - other * d * IMPACT * OURS
        for p, to in ((mine, _shift(index, d, 0)), (other, _shift(index, 0, d))):
            moves[index.ravel(), to.ravel()] -= DISCOUNT * p.ravel()
            moves[index.ravel(), index.ravel()] += DISCOUNT * p.ravel()
    moves -= DISCOUNT * np.eye(N * N)
    return np.linalg.solve(moves, reward.ravel()).reshape(N, N)


def value(us: Strategy, rival: Strategy) -> float:
    return float(_values(us, rival)[FLAT])


def _best_quote(theirs, they_can, fill, lose) -> np.ndarray:
    """Best distance when a fill is worth `distance + fill` and losing the trade `lose`.

    The optimum is where distance + fill - expected = 1/PICKY. That gap crosses the target only
    once, from below, so bisection cannot miss it.
    """
    low, high = np.full((N, N), LOW), np.full((N, N), HIGH)
    b = np.exp(-PICKY * theirs) * they_can
    for _ in range(60):
        mid = (low + high) / 2
        a = np.exp(-PICKY * mid)
        expected = (a * (mid + fill) + b * lose) / (LEAVE + a + b)
        above = mid + fill - expected > 1 / PICKY
        low, high = np.where(above, low, mid), np.where(above, mid, high)
    return (low + high) / 2


def best_response(rival: Strategy) -> tuple[Strategy, float]:
    """Exact best answer to a fixed rival, by policy iteration."""
    us, worth = Strategy(np.ones((N, N)), np.ones((N, N))), -np.inf
    while True:
        v = _values(us, rival)
        if v[FLAT] <= worth + 1e-12:
            return us, float(v[FLAT])
        worth, quotes = v[FLAT], []
        for _, theirs, _, they, d in _sides(us.ask, us.bid, rival):
            fill = -d * IMPACT * (OURS + d) + DISCOUNT * (_shift(v, d, 0) - v)
            lose = -d * IMPACT * OURS + DISCOUNT * (_shift(v, 0, d) - v)
            quotes.append(_best_quote(theirs, they, fill, lose))
        us = Strategy(*quotes)


def gain(s: Strategy) -> float:
    """What a perfect opponent-reader gains over simply playing `s` back, vs the equilibrium value."""
    return (best_response(s)[1] - value(s, s)) / _equilibrium_value()


_cache: dict[str, Strategy] = {}


def equilibrium() -> Strategy:
    if "eq" not in _cache:
        s = Strategy(np.full((N, N), 0.5), np.full((N, N), 0.5))
        for _ in range(500):
            best, _ = best_response(s)
            change = max(np.abs(best.ask - s.ask)[1:].max(), np.abs(best.bid - s.bid)[:-1].max())
            s = Strategy((s.ask + best.ask) / 2, (s.bid + best.bid) / 2)
            if change < 1e-9:
                break
        else:
            raise RuntimeError(f"equilibrium search did not settle: {change}")
        _cache["eq"] = s
    return _cache["eq"]


def _equilibrium_value() -> float:
    return value(equilibrium(), equilibrium())


# --- learning the same game by self-play ---


def self_play(seed: int, minutes: float, games: int = 4096, steps: int = 64) -> Strategy:
    """PPO with one network playing both dealers, knowing nothing about the solution."""
    import torch
    from torch import nn

    gen = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        net = lambda out: nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, out)
        )
        actor, critic = net(2), net(1)
    nn.init.zeros_(actor[-1].weight)
    nn.init.ones_(actor[-1].bias)
    log_std = nn.Parameter(torch.full((2,), -1.0))
    params = [*actor.parameters(), *critic.parameters(), log_std]
    opt = torch.optim.Adam(params, 1e-3)

    def see(q):  # both dealers' views, [game, dealer, 4]
        x = torch.stack([q, q.flip(1)], -1) / CAP
        return torch.cat([x, x**2], -1)

    def reset(n):
        return torch.randint(-CAP, CAP + 1, (n, 2), generator=gen).float()

    def play_step(q, act):
        reward, picks = -CHARGE * q**2, []
        for side, d in ((0, -1), (1, +1)):
            quote = act[..., side].clamp(LOW, HIGH)
            can = q > -CAP if d < 0 else q < CAP
            w = torch.exp(-PICKY * quote) * can
            p = ARRIVE * w / (LEAVE + w.sum(1, keepdim=True))
            reward = reward + p * (quote - d * IMPACT * (q + d)) - p.flip(1) * d * IMPACT * q
            picks.append(p)
        edges = torch.cat(picks, 1).cumsum(1)
        k = (torch.rand(len(q), 1, generator=gen) > edges).sum(1)
        move = torch.tensor([[-1, 0], [0, -1], [1, 0], [0, 1], [0, 0]]).float()
        return reward, q + move[k]

    q, began = reset(games), time.monotonic()
    while (done := (time.monotonic() - began) / (60 * minutes)) < 1:
        for group in opt.param_groups:
            group["lr"] = 1e-3 * max(0.03, 1 - done)
        seen, acts, logps, rewards, values = [], [], [], [], []
        with torch.no_grad():
            for t in range(steps + 1):
                x = see(q)
                values.append(critic(x)[..., 0])
                if t == steps:
                    break
                mean = actor(x)
                act = mean + log_std.exp() * torch.randn(mean.shape, generator=gen)
                logps.append(torch.distributions.Normal(mean, log_std.exp()).log_prob(act).sum(-1))
                seen.append(x)
                acts.append(act)
                reward, q = play_step(q, act)
                rewards.append(reward)
                again = torch.rand(games, generator=gen) < 0.01
                q[again] = reset(int(again.sum()))
        # restarts are rare and random, so treating them as ordinary moves adds only a little noise
        v, r = torch.stack(values), torch.stack(rewards)
        adv, g = torch.zeros_like(r), 0
        for t in reversed(range(steps)):
            g = r[t] + DISCOUNT * v[t + 1] - v[t] + DISCOUNT * 0.9 * g
            adv[t] = g
        target = (adv + v[:-1]).reshape(-1)
        adv = ((adv - adv.mean()) / adv.std()).reshape(-1)
        x, a, lp = (torch.stack(z).flatten(0, 2) for z in (seen, acts, [p[..., None] for p in logps]))
        for _ in range(3):
            for ix in torch.randperm(len(x), generator=gen).split(32768):
                dist = torch.distributions.Normal(actor(x[ix]), log_std.exp())
                ratio = (dist.log_prob(a[ix]).sum(-1) - lp[ix, 0]).exp()
                gained = torch.min(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                loss = ((critic(x[ix])[..., 0] - target[ix]) ** 2).mean() / 2 - gained
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    log_std.clamp_(max=-1.0 - 2.0 * done)  # explore less and less
    with torch.no_grad():
        grid = torch.tensor(np.stack([OURS, THEIRS], -1), dtype=torch.float32) / CAP
        out = actor(torch.cat([grid, grid**2], -1)).double().numpy()
    return Strategy(out[..., 0], out[..., 1])


if __name__ == "__main__":  # python -m skew.theory SEED MINUTES FOLDER
    import torch

    torch.set_num_threads(1)
    seed, minutes, folder = int(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    s = self_play(seed, minutes)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"selfplay_{seed}.npz", ask=s.ask, bid=s.bid)
    result = {"seed": seed, "minutes": minutes, "gain": gain(s), "value": value(s, s)}
    print(json.dumps(result | {"equilibrium_value": _equilibrium_value()}), flush=True)
