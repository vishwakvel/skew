import io
import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from skew import windows as w
from skew.data import Day

S = 1_000_000
T0 = 1_796_083_200 * S  # 1 December 2026, midnight UTC


def made_up_day(seconds=3000, seed=0, gaps=(), late=()):
    """A quote every half second and a trade every second, all arriving 300 ms late."""
    rng = np.random.default_rng(seed)
    ts = T0 + np.arange(2 * seconds) * S // 2
    mid = 100 + 0.01 * np.cumsum(rng.integers(-1, 2, len(ts)))
    recv = ts + 300_000
    quotes = pl.DataFrame(
        {"ts": ts, "recv": recv, "bid_px": mid - 0.01, "ask_px": mid + 0.01}
        | {"bid_sz": rng.uniform(5, 50, len(ts)), "ask_sz": rng.uniform(5, 50, len(ts))}
    )
    tt = T0 + np.arange(seconds) * S + 250_000
    arrives = tt + 300_000
    for k in late:
        arrives[k:] = np.maximum(arrives[k:], tt[k] + 4 * S)
    side = rng.choice([-1, 1], seconds)
    px = mid[np.searchsorted(ts, tt, side="right") - 1] + 0.01 * side
    trades = pl.DataFrame(
        {"ts": tt, "recv": arrives, "side": side, "px": px, "sz": rng.uniform(1, 9, seconds)}
    )
    return Day(quotes, trades, {}, True, list(gaps))


def cut(day, **kw):
    kw = {"starts": [T0 + 1000 * S], "funding": np.empty((0, 2))} | kw
    return w.cut("HYPE", day, made_up_day(seed=9), **kw)


def scrambled_after(day, moment):
    """The same day, but with nonsense in everything that arrives after `moment`."""
    late = pl.col("recv") > moment
    prices = [
        pl.when(late).then(pl.col(c) * 3 + 7).otherwise(pl.col(c)).alias(c) for c in ("bid_px", "ask_px")
    ]
    sizes = [pl.when(late).then(pl.lit(999.0)).otherwise(pl.col(c)).alias(c) for c in ("bid_sz", "ask_sz")]
    trades = day.trades.with_columns(
        *(pl.when(late).then(pl.lit(777.0)).otherwise(pl.col(c)).alias(c) for c in ("px", "sz")),
        side=pl.when(late).then(-pl.col("side")).otherwise(pl.col("side")),
    )
    return Day(day.quotes.with_columns(*prices, *sizes), trades, {}, True, [])


@pytest.mark.parametrize("second", [0, 57, 399])
@pytest.mark.parametrize("delay", [None, 0, 700_000])
def test_future_does_not_matter(second, delay):
    day = made_up_day()
    if delay is not None:  # the override replaces recorded arrival times
        moved = lambda df: df.with_columns(recv=pl.col("ts") + delay)
        shown = Day(moved(day.quotes), moved(day.trades), {}, True, [])
    else:
        shown = day
    moment = T0 + (1000 + second) * S
    btc = made_up_day(seed=9)
    kw = {"starts": [T0 + 1000 * S], "funding": np.empty((0, 2)), "info_delay_us": delay}
    before = w.cut("HYPE", day, btc, **kw)[0]
    after = w.cut("HYPE", scrambled_after(shown, moment), btc, **kw)[0]
    np.testing.assert_array_equal(before.seen[: second + 1], after.seen[: second + 1])
    assert before.unit == after.unit and before.size == after.size
    if second < 399:
        assert not np.array_equal(before.seen, after.seen)


def test_bitcoin_future_does_not_matter():
    day, btc = made_up_day(), made_up_day(seed=9)
    kw = {"starts": [T0 + 1000 * S], "funding": np.empty((0, 2))}
    a = w.cut("HYPE", day, btc, **kw)[0].seen
    b = w.cut("HYPE", day, scrambled_after(btc, T0 + 1050 * S), **kw)[0].seen
    np.testing.assert_array_equal(a[:51], b[:51])
    assert not np.array_equal(a, b)


def test_window_touching_a_gap_is_dropped():
    begins, ends = 1000 - w.BEFORE, 1000 + w.SECONDS + w.AFTER
    for at, kept in [(begins - 5, 1), (begins + 1, 0), (1200, 0), (ends - 1, 0), (ends + 5, 1)]:
        gap = (T0 + at * S, T0 + at * S + 1000)
        assert len(cut(made_up_day(gaps=[gap]))) == kept, at


def test_gap_in_bitcoin_also_drops_the_window():
    btc = made_up_day(seed=9, gaps=[(T0 + 1200 * S, T0 + 1201 * S)])
    assert w.cut("HYPE", made_up_day(), btc, [T0 + 1000 * S], np.empty((0, 2))) == []


def test_late_trade_is_unseen_but_can_fill():
    on_time, late = cut(made_up_day())[0], cut(made_up_day(late=[1020]))[0]
    trades = w.VIEW.index("last_trade")
    assert on_time.seen[21, trades] != 0
    assert late.seen[21, trades] == 0  # not arrived yet
    np.testing.assert_array_equal(on_time.trades.ts, late.trades.ts)  # still there for fills


def test_inputs_by_hand():
    x = cut(made_up_day())[0]
    day = made_up_day()
    k, now = 40, T0 + 1040 * S
    q = day.quotes.filter(pl.col("recv") <= now)
    earlier = day.quotes.filter(pl.col("recv") <= now - S)
    mid = lambda d: (d["bid_px"][-1] + d["ask_px"][-1]) / 2
    get = lambda name: x.seen[k, w.NAMES.index(name)]
    assert x.unit == pytest.approx(0.02)
    assert get("last_move") == pytest.approx((mid(q) - mid(earlier)) / 0.02, abs=1e-4)
    b, a = q["bid_sz"][-1], q["ask_sz"][-1]
    assert get("imbalance") == pytest.approx((b - a) / (b + a), abs=1e-5)
    last = day.trades.filter((pl.col("recv") <= now) & (pl.col("recv") > now - S))
    assert get("last_trade") == pytest.approx(last["side"][0])
    assert get("best_ask") == pytest.approx(0.5, abs=1e-4)
    assert get("since_quote") == pytest.approx(np.log1p(0.2), abs=1e-5)  # sent at .5, arrived at .8
    assert get("since_trade") == pytest.approx(np.log1p(0.45), abs=1e-5)  # sent at .25, arrived at .55


def test_windows_back_to_back_cover_the_day():
    starts = w.back_to_back(T0, T0 + 3000 * S)
    assert starts[0] == T0 + w.BEFORE * S
    assert set(np.diff(starts)) == {w.SECONDS * S}
    assert starts[-1] + (w.SECONDS + w.AFTER) * S <= T0 + 3000 * S


def test_held_out_coin_is_refused():
    with pytest.raises(PermissionError):
        w.windows("SOL", date(2026, 12, 1), "tardis", seed=0, count=1)
    with pytest.raises(PermissionError):
        w.windows("SOL", date(2026, 12, 25), "live", seed=0, count=1)


def test_unfinished_day_is_refused():
    with pytest.raises(ValueError, match="not over"):
        w.windows("HYPE", date(2999, 1, 1), "live", seed=0, count=1)


def test_held_out_windows_need_a_reason_and_the_opening(monkeypatch, tmp_path):
    from skew import windows as w

    day, asked = date(2026, 12, 25), []
    for reason in (None, "final test"):  # nothing is open yet, whatever the reason
        with pytest.raises(PermissionError):
            w.windows("SOL", day, "live", 0, root=tmp_path, reason=reason)
    (tmp_path / "exams/freeze.json").parent.mkdir(exist_ok=True)
    (tmp_path / "exams/freeze.json").write_text("{}")
    monkeypatch.setattr(
        w, "load_day", lambda coin, day, source, reason, root: asked.append((coin, reason)) or 1 / 0
    )
    with pytest.raises(PermissionError):
        w.windows("SOL", day, "live", 0, root=tmp_path)
    with pytest.raises(ZeroDivisionError):
        w.windows("SOL", day, "live", 0, root=tmp_path, reason="final test")
    assert asked == [("SOL", "final test")]


def test_half_fetched_funding_is_fetched_again(monkeypatch, tmp_path):
    day, asked = date(2026, 12, 24), []
    hours = [w.midnight(day) // 1000 + k * 3_600_000 for k in range(24)]

    def reply(request, timeout):
        asked.append(request)
        some = hours[:15] if len(asked) == 1 else hours
        return io.BytesIO(json.dumps([{"time": h, "fundingRate": "0.1"} for h in some]).encode())

    monkeypatch.setattr(w.urllib.request, "urlopen", reply)
    monkeypatch.setattr(w.time, "sleep", lambda s: None)
    for _ in range(3):
        w.fetch_funding(["ADA"], [day], tmp_path)
    assert len(asked) == 2 and len(w.funding_rates("ADA", tmp_path)) == 24


def test_a_cached_day_appears_whole_or_not_at_all(monkeypatch, tmp_path):
    day, seen = date(2026, 12, 24), []
    folder = tmp_path / "data/windows/live" / str(day)
    monkeypatch.setattr(w, "load_day", lambda *a: made_up_day())
    real = w.pl.DataFrame.write_parquet

    def watched(self, path, *a, **kw):
        seen.append(str(path))
        return real(self, path, *a, **kw)

    monkeypatch.setattr(w.pl.DataFrame, "write_parquet", watched)
    w._live_day("ADA", day, tmp_path)
    final = {"ADA.quotes.parquet", "ADA.trades.parquet", "ADA.json"}
    assert {p.name for p in folder.iterdir()} == final  # nothing left over
    assert len(seen) == 2 and not any(p.endswith(tuple(final)) for p in seen)
    assert w._live_day("ADA", day, tmp_path).quotes.equals(made_up_day().quotes)
