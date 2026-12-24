from datetime import date

import numpy as np
import polars as pl
import pytest

from skew import calibrate
from skew.calibrate import coin_day, market, pickoffs
from skew.data import Day

SEC = 1_000_000
TRUE = {"impact": 0.2, "one_sided": 0.4, "persist": 0.95, "drift": 0.02, "vol": 1.0}


def day(times, side, mid, half=0.5, quote_times=None):
    """One trade per time. `mid[i]` is quoted just before trade i, unless times are given."""
    qt = times - 1 if quote_times is None else quote_times
    f = np.ones(len(mid))
    quotes = pl.DataFrame({"ts": qt, "bid_px": mid - half, "ask_px": mid + half, "bid_sz": f, "ask_sz": f})
    trades = pl.DataFrame({"ts": times, "side": side.astype(np.int8), "px": mid[: len(side)], "sz": 1.0})
    return Day(quotes, trades, {}, True, [])


def made_up_market(n=200_000, seed=0):
    rng, t = np.random.default_rng(seed), TRUE
    # the simulator's own model: units where half a spread is 0.5
    flips = rng.random(n) > t["persist"]
    fresh = rng.choice([-1, 1], n)
    last = np.maximum.accumulate(np.where(flips | (np.arange(n) == 0), np.arange(n), 0))
    informed = fresh[last]
    side = np.where(rng.random(n) < 0.5 * (1 + t["one_sided"] * informed), 1, -1)
    move = t["impact"] * side + t["drift"] * informed + t["vol"] * rng.normal(size=n)
    mid = 1e6 + np.concatenate([[0], np.cumsum(move)[:-1]])
    return day(np.arange(1, n + 1) * SEC, side, mid)


def test_recovers_known_settings():
    # `vol` is the size of a whole one-trade move, so it includes impact and drift
    got = market([coin_day(made_up_market(seed=s)) for s in range(5)])
    assert got["impact"] == pytest.approx(TRUE["impact"], rel=0.15)
    assert got["one_sided"] == pytest.approx(TRUE["one_sided"], rel=0.15)
    assert 1 - got["persist"] == pytest.approx(0.05, rel=0.4)
    assert got["drift"] == pytest.approx(TRUE["drift"], abs=0.01)
    assert got["vol"] == pytest.approx(TRUE["vol"], rel=0.15)


def test_mid_is_taken_before_the_trade():
    n = 2000
    times, side = np.arange(1, n + 1) * SEC, np.tile([1, -1], n // 2)
    # the quote jumps by 1 exactly when each trade happens, up on buys and down on sells
    mid = 100 + np.concatenate([[0], np.cumsum(side)])
    d = day(times, side, mid.astype(float), quote_times=np.concatenate([[0], times]))
    assert coin_day(d)["reach_1"] == pytest.approx(1 / 0.5, rel=0.01)


def test_thin_days_are_skipped():
    n = 1499
    assert coin_day(day(np.arange(1, n + 1) * SEC, np.ones(n), np.full(n, 100.0))) is None


def test_trades_at_the_same_moment_count_once():
    n = 3000
    times = np.repeat(np.arange(1, n // 2 + 1), 2) * SEC
    d = day(times, np.ones(n), np.full(n, 100.0))
    assert coin_day(d)["trades"] == n // 2


def test_pickoffs_zero_when_the_book_never_moves():
    n = 3000
    d = day(np.arange(1, n + 1) * SEC, np.ones(n), np.full(n, 100.0))
    assert all(chance == 0 for chance, _ in pickoffs(d))


def test_pickoffs_see_a_fast_jump():
    """The mid jumps by 2 spreads every 10 trades: a quote 200 ms behind is reached every time."""
    n = 3000
    times = np.arange(1, n + 1) * SEC
    mid = 100 + 2.0 * (np.arange(n) // 10)
    # quotes change halfway between trades, so the jump lands after the old quote was set
    d = day(times, np.ones(n), mid, quote_times=times - SEC // 2)
    chance, size = pickoffs(d)[0]
    assert chance * np.exp(-0.5 / size) == pytest.approx(0.05, abs=0.01)  # 1 in 10, one side of two


def test_no_held_out_coin_is_read(monkeypatch, tmp_path):
    seen = []

    def fake(coin, when, source):
        seen.append((coin, when))
        raise FileNotFoundError

    monkeypatch.setattr(calibrate, "load_day", fake)
    calibrate.measure("ADA")
    assert len(seen) == 12 and all(d < date(2026, 7, 1) for _, d in seen)
    assert set(calibrate.coins()) == set(calibrate._config("coins")["train"])
