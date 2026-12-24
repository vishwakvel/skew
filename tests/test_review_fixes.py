"""Problems an independent review found. Each of these failed before its fix."""

import dataclasses
import json
import math

import numpy as np
import polars as pl
import pytest
import torch

from skew.baselines import SPECS
from skew.calibrate import coin_day, market, pickoffs
from skew.data import Day
from skew.sim import Market
from skew.views import ALWAYS, NEVER, Quote
from tests.test_calibrate import SEC, day
from tests.test_sim import flat

ROW = {"trades": 9999, "reach_1": 0.5, "reach_20": 1.0, "alike_5": 0.11, "alike_20": 0.06, "move": 3.6}


def write(path, coin):
    path.write_text(json.dumps({"X": coin}))
    return path


def test_simulated_trades_measure_like_real_ones(tmp_path):
    """Settings -> simulated trades -> the same measurements we started from."""
    coin = market([ROW]) | {"pickoffs": [[0.0, 0.0, 0.5]], "push": 0.5}
    games, steps = 48, 4000
    m = Market(games, ("static",), seed=1, markets=write(tmp_path / "m.json", coin), jitter=0.0)
    mids, trades = [], []
    for _ in range(steps):
        mids.append(m.mid.clone())
        m.step(flat(games, 0.6, 0.6, hedge=ALWAYS))  # a full dealer would choke off one-sided flow
        trades.append(m.last_trade.clone())
    mids, trades = torch.stack(mids).double().numpy() + 1e6, torch.stack(trades).numpy()
    rows, clock = [], np.arange(1, steps + 1) * SEC
    for g in range(games):
        hit = trades[:, g] != 0
        q = pl.DataFrame({"ts": clock - 1, "bid_px": mids[:, g] - 0.5, "ask_px": mids[:, g] + 0.5})
        t = pl.DataFrame({"ts": clock[hit], "side": trades[hit, g].astype(np.int8)})
        rows.append(coin_day(Day(q, t, {}, True, [])))
    got = {k: np.mean([r[k] for r in rows if r]) for k in ROW}
    assert sum(r is not None for r in rows) > 30
    for k in ("reach_1", "reach_20", "alike_5", "alike_20", "move"):
        assert got[k] == pytest.approx(ROW[k], rel=0.2), (k, got)


def test_pickoff_loss_counts_the_spread():
    """The book jumps 2 spreads: our ask 0.5 above the old mid is then 1.5 below the new mid."""
    n = 3000
    times = np.arange(1, n + 1) * SEC
    mid = 100 + 2.0 * (np.arange(n) // 10)
    _, losses = pickoffs(day(times, np.ones(n), mid, quote_times=times - SEC // 2))
    assert np.mean(losses) == pytest.approx(1.5, abs=0.05)


def test_dangerous_stretches_are_not_softened():
    """The rate at half a spread must survive the limit on the chance of a jump."""
    n = 6000
    rng = np.random.default_rng(0)
    times = np.arange(1, n + 1) * SEC
    jump = np.where(rng.random(n) < 0.5, rng.exponential(0.35, n) + 0.75, 0)
    mid = 1000 + np.cumsum(jump * rng.choice([-1, 1], n))
    fits, _ = pickoffs(day(times, np.ones(n), mid, quote_times=times - SEC // 2))
    bid_past = jump - 0.5 >= 0.5
    want = bid_past.mean() / 2 * 0.6  # one side of two, in steps rather than trades
    got = np.mean([c * math.exp(-max(0.5 - start, 0) / size) for c, start, size in fits])
    assert got == pytest.approx(want, rel=0.1)


@pytest.mark.parametrize("name", ["fixed", "as", "glft"])
def test_every_formula_can_stop_quoting(name):
    m = Market(4, ("static",), seed=0)
    settings = SPECS[name].start.clone()
    settings[-1] = math.log(0.01)  # the last setting is the cutoff
    q = SPECS[name].build(settings)(m.view())
    assert (q.ask_off > 5).all() and (q.bid_off > 5).all()


def test_a_draw_of_exactly_zero_does_not_trade():
    m = Market(50, ("static",), seed=1, skill=0.0)
    m.rand = lambda *shape: torch.zeros(50, *shape)
    q = dataclasses.replace(flat(50), ask_off=torch.full((50,), 200.0))
    m.step(q)
    assert (m.view().inv >= 0).all()


def test_gradients_are_right_over_several_steps():
    """Jumps feed back into later quotes, so their size must be part of the gradient."""
    n, steps, h = 400_000, 6, 0.05

    def run(a):
        m, rewards, logps = Market(n, ("static",), seed=4, skill=1.0), [], []
        never = torch.full((n,), NEVER)
        for _ in range(steps):
            v = m.view()
            lean = 0.4 * v.last_jump.clamp(-3, 3)
            rewards.append(m.step(Quote(a - lean, a + lean, never, never, never)))
            logps.append(m.logp)
        return torch.stack(rewards), torch.stack(logps)

    with torch.no_grad():
        slope = (run(torch.full((n,), 0.6 + h))[0] - run(torch.full((n,), 0.6 - h))[0]).sum(0) / (2 * h)
    a = torch.full((n,), 0.6, requires_grad=True)
    r, logp = run(a)
    later = r.detach().flip(0).cumsum(0).flip(0) - r.detach()
    later = later - later.mean(1, keepdim=True)
    (g,) = torch.autograd.grad((r + logp * later).sum(), a)
    error = ((slope.std() ** 2 + g.std() ** 2) / n) ** 0.5
    assert abs(slope.mean() - g.mean()) < 3 * error
