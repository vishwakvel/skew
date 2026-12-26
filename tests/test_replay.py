from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from skew import replay as fast
from skew import windows as w
from skew.referee import GRID, LEVELS, Fees, replay, steady
from tests.test_referee import market

FEES = Fees()
has_data = Path("data/funding/ZEC.json").exists()


def busy_market(seed, unit=0.02, info=300_000):
    rng = np.random.default_rng(seed)
    n = 2200
    times = np.sort(rng.uniform(-4, 780, n)).round(3)
    mid = 100 + 0.01 * np.cumsum(rng.choice([-3, -1, 0, 0, 1, 3], n))
    wide = 0.01 * rng.integers(1, 3, n)
    book = [(t, round(m - x, 2), round(m + x, 2)) for t, m, x in zip(times, mid, wide)]
    trades = []
    for t in np.sort(rng.uniform(0, 410, 900)).round(3):
        k = np.searchsorted(times, t) - 1
        s = rng.choice([-1, 1])
        trades.append((t, s, round((book[k][2] if s > 0 else book[k][1]) + s * 0.01 * rng.integers(0, 4), 2)))
    return market(book, trades, unit=unit, info=info)


def by_inventory(seed):
    """No luck involved: grid distances, sides and hedges that depend on second and inventory."""
    rng = np.random.default_rng(seed)
    table = np.zeros((w.SECONDS, LEVELS, 5))
    table[..., :2] = rng.choice(GRID[1:9], (w.SECONDS, LEVELS, 2))
    table[..., 2] = np.where(rng.random((w.SECONDS, LEVELS)) < 0.15, 90, -90)
    table[..., 3:] = np.where(rng.random((w.SECONDS, LEVELS, 2)) < 0.2, 90, -90)
    return table


def random_table(seed):
    rng = np.random.default_rng(seed)
    q = np.arange(-6, 7)[:, None]
    base = np.concatenate([0.9 - 0.1 * q, 0.9 + 0.1 * q, np.abs(q) - 5, 0 * q - 2, 0 * q - 2], 1)
    return base + rng.normal(size=(w.SECONDS, LEVELS, 5)) * [0.4, 0.4, 1, 1, 1]


def ours(m, table, **kw):
    s = fast.summary(torch.tensor(table[None], dtype=torch.float32), fast.outcomes([m]), **kw)
    return {k: float(v[0]) for k, v in s.items()}


@pytest.mark.parametrize("info", [0, 120_000, 350_000, 800_000])
def test_exactly_the_same_as_the_referee_without_luck(info):
    checked = 0
    for seed in range(12):
        m = busy_market(seed, info=info)
        for table in (steady(0.4), steady(1.0), steady(1.0, hedge=True), by_inventory(seed)):
            a, b = replay(m, table, fees=FEES), ours(m, table)
            assert (b["fills"], b["hedges"]) == pytest.approx((a.fills, a.hedges), abs=1e-3)
            assert b["profit"] == pytest.approx(a.profit, abs=0.02 + 2e-4 * abs(a.profit))
            checked += a.fills
    assert checked > 1000


def test_lucky_choices_agree_on_average():
    m, table = busy_market(3), random_table(0)
    many = [replay(m, table, seed=s, fees=FEES) for s in range(600)]
    b = ours(m, table)
    for name in ("fills", "profit", "hedges", "held"):
        x = np.array([getattr(r, name) for r in many])
        assert b[name] == pytest.approx(
            x.mean(), abs=4 * x.std() / len(x) ** 0.5 + (0.02 if name == "held" else 0)
        )


def test_value_is_the_summary_plus_bonus():
    markets = [busy_market(s) for s in range(4)]
    b = fast.outcomes(markets)
    table = torch.tensor(np.stack([random_table(s) for s in range(4)]), dtype=torch.float32)
    s = fast.summary(table, b)
    v = fast.value(table, b, bonus=torch.tensor([0.0, 1.0, 2.0, 4.0]), risk=0.0)
    want = s["profit"] + torch.tensor([0.0, 1.0, 2.0, 4.0]) * s["fills"]
    torch.testing.assert_close(v[:, 6], want, rtol=1e-3, atol=1e-2)


def test_gradient_matches_finite_differences():
    b = fast.outcomes([busy_market(1), busy_market(2)])
    b = fast.part(b, slice(None), slice(100, 130))
    table = torch.tensor(np.stack([random_table(s)[100:130] for s in (1, 2)])).requires_grad_()
    bonus, start = torch.tensor([1.5, 3.0]), torch.softmax(-0.7 * torch.arange(-6, 7.0).abs(), 0)
    score = fast.objective(table, b, bonus, 0.001, start)
    brute = lambda x: (fast.value(x, b, bonus, 0.001) * start).sum(1).mean()
    assert score.item() == pytest.approx(brute(table).item(), rel=1e-6)
    g = torch.autograd.grad(score, table)[0]
    for action in range(5):  # the largest slopes of every kind of choice
        size = g[..., action].abs().flatten()
        for i in size.argsort(descending=True)[:60:6].tolist():
            step = torch.zeros_like(table)
            step[..., action].view(-1)[i] = 1e-5
            slope = (brute(table.detach() + step) - brute(table.detach() - step)) / 2e-5
            assert g[..., action].flatten()[i].item() == pytest.approx(slope.item(), rel=1e-2, abs=1e-6)


def test_one_tick_spread_gives_equal_results():
    # the spread is one tick, so distances up to half a spread all round to the best price
    book = [(k * 0.4, 199.99 + 0.01 * (k // 7 % 3), 200.00 + 0.01 * (k // 7 % 3)) for k in range(1900)]
    m = market(
        book, [(k + 0.5, 1 if k % 2 else -1, 200.02 if k % 2 else 199.98) for k in range(399)], unit=0.01
    )
    b = fast.outcomes([m])
    for d in range(1, 4):
        assert torch.equal(b.when[:, :, :, 0], b.when[:, :, :, d])
        assert torch.equal(b.gain[:, :, :, 0], b.gain[:, :, :, d])
    assert (b.when > 0).any()


def test_part_keeps_everything_lined_up():
    b = fast.outcomes([busy_market(s) for s in range(3)])
    p = fast.part(b, torch.tensor([2]), slice(50, 60))
    assert torch.equal(p.gain[0], b.gain[2, 50:60]) and torch.equal(p.seen[0], b.seen[2, 50:60])
    assert p.spread_bps.shape == (1,)


@pytest.mark.skipif(not has_data, reason="needs the downloaded history")
def test_agrees_with_referee():
    """The plan's gate: 2% on fills and profit over 200 real windows, three kinds of maker."""
    found = []
    for coin in ("HYPE", "AAVE", "NEAR", "SUI", "ZEC"):
        found += w.windows(coin, date(2026, 12, 1), "tardis", seed=1, count=44)
    assert len(found) >= 200
    b = fast.outcomes(found)
    for table in (steady(1.0), by_inventory(5), random_table(5)):
        tables = torch.tensor(table, dtype=torch.float32).expand(len(found), -1, -1, -1)
        s = fast.summary(tables, b)
        runs = [replay(m, table, seed=k) for k in range(3) for m in found]
        for name in ("fills", "profit"):
            theirs = np.array([getattr(r, name) for r in runs]).sum() / 3
            assert s[name].sum().item() == pytest.approx(theirs, rel=0.02), name


def test_markets_where_nothing_happens():
    """Newly listed coins can go a whole window without a quote or a trade, on one side or both."""
    still = [(0, 99.99, 100.01)]
    for trades in ([], [(5.5, 1, 100.09)]):
        m = market(still, trades)
        for table in (steady(1.0), by_inventory(1)):
            a, b = replay(m, table, fees=FEES), ours(m, table)
            assert (b["fills"], b["hedges"]) == pytest.approx((a.fills, a.hedges), abs=1e-3)
            assert b["profit"] == pytest.approx(a.profit, abs=0.02)
