"""Cut real market days into short windows for replay.

A window is 400 decisions, one a second. `seen` is what a maker could know at each decision, built
only from data that had *arrived* by then. The raw quotes and trades travel with it, stamped with
exchange time, because they decide fills whether or not we had heard of them.

    python -m skew.windows funding           fetch hourly funding rates for the training coins
"""

import json
import os
import sys
import time
import urllib.request
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import polars as pl

from skew.data import DAY_US, Day, _config, check_access, load_day, sz_decimals
from skew.sim import WIDE

SEC = 1_000_000
SECONDS = 400
WARM_UP = 600  # seconds of history behind the first decision
BEFORE = WARM_UP + 310  # the oldest input looks 300 s further back
AFTER = 305  # price moves are followed for 300 s after a fill
ORDER_DELAY_US = 200_000
MAX_INFO_DELAY_US = 800_000  # with a longer delay a fill could stay unknown for two decisions
NOTIONAL, SHARE_OF_TOP, SMALLEST = 100.0, 0.05, 10.0  # dollars; the exchange's minimum is $10

# The simulator's names for what every dealer sees, measured from the tape. See `View`.
VIEW = (
    *("best_ask", "best_bid", "best_fast_ask", "best_fast_bid", "best_slow_ask", "best_slow_bid"),
    *("last_trade", "flow_fast", "flow_slow", "ret_fast", "ret_slow", "last_move"),
    *("move", "impact", "jump_size", "last_jump"),
)
# What only a real market has. Bitcoin's moves are in units of this coin's spread.
EXTRA = (
    *("imbalance", "ret_30", "ret_300", "btc_1", "btc_5", "btc_30", "btc_300"),
    *("trades_5", "trades_60", "since_trade", "since_quote", "spread_bps", "info_delay"),
)
NAMES = VIEW + EXTRA


class Quotes(NamedTuple):
    ts: np.ndarray
    recv: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_sz: np.ndarray
    ask_sz: np.ndarray


class Trades(NamedTuple):
    ts: np.ndarray
    recv: np.ndarray
    side: np.ndarray  # +1 the taker bought
    px: np.ndarray
    sz: np.ndarray


@dataclass(frozen=True)
class Window:
    coin: str
    start: int  # time of the first decision, UTC microseconds
    unit: float  # the typical spread, in price
    size: float  # coins per quote
    decimals: int  # the coin's size decimals, which set its legal prices
    seen: np.ndarray  # [second, NAMES]
    quotes: Quotes
    trades: Trades
    funding: np.ndarray  # rows of (time, rate paid by longs) inside the window
    fill_delay: int  # how long our own fills take to reach us


def at(times: np.ndarray, when) -> np.ndarray:
    """Index of the last row at or before `when`."""
    return np.maximum(np.searchsorted(times, when, side="right") - 1, 0)


def _tape(day: Day, delay: int | None) -> tuple[Quotes, Trades]:
    """Sorted arrays. With `delay`, everything arrives exactly that long after it happened."""
    q, t = day.quotes, day.trades
    col = lambda df, *names: (df[n].to_numpy() for n in names)
    qts, qrecv, *rest = col(q, "ts", "recv", "bid_px", "ask_px", "bid_sz", "ask_sz")
    tts, trecv, *trest = col(t, "ts", "recv", "side", "px", "sz")
    if delay is not None:
        qrecv, trecv = qts + delay, tts + delay
    return Quotes(qts, qrecv, *rest), Trades(tts, trecv, *trest)


def _decayed(x: np.ndarray, weight: float) -> np.ndarray:
    out, now = np.empty_like(x), x[:, 0]
    for k in range(x.shape[1]):
        out[:, k] = now = now + weight * (x[:, k] - now)
    return out


def _see(q: Quotes, t: Trades, btc: Quotes, starts: np.ndarray):
    """Everything a maker knows at each decision: [window, second, NAMES], and each window's spread
    and typical dollar size at the best price."""
    now = starts[:, None] + np.arange(-WARM_UP, SECONDS) * SEC
    i, before = at(q.recv, now), at(q.recv, now - SEC)
    mids, spreads = (q.bid + q.ask) / 2, q.ask - q.bid
    mid, past = mids[i], mids[before]
    warm = slice(1, WARM_UP + 1)  # up to and including the first decision
    unit = spreads[i][:, warm].mean(1)
    top = ((q.bid_sz + q.ask_sz) / 2 * mids)[i][:, warm].mean(1)
    u = unit[:, None]

    a, b = np.searchsorted(t.recv, now - SEC, side="right"), np.searchsorted(t.recv, now, side="right")
    value = t.sz * t.px
    signed, total = (np.concatenate([[0], np.cumsum(x)]) for x in (t.side * value, value))
    trade = np.where(b > a, (signed[b] - signed[a]) / np.maximum(total[b] - total[a], 1e-12), 0.0)
    move = (mid - past) / u
    small = move.clip(-15, 15)
    jumped = (q.bid[i] > past) | (q.ask[i] < past)  # the best price went past the old middle
    jump = np.where(jumped, small, 0.0)
    best = [((q.ask[i] - mid) / u).clip(max=WIDE), ((mid - q.bid[i]) / u).clip(max=WIDE)]
    impact, x = np.empty_like(move), np.zeros(len(starts))
    for k in range(move.shape[1]):
        impact[:, k] = x = x + 0.02 * np.abs(trade[:, k]) * (trade[:, k] * small[:, k] - x)

    ret = lambda s: (mid - mids[at(q.recv, now - s * SEC)]) / u
    coins = (btc.bid + btc.ask) / 2
    btc_now = coins[at(btc.recv, now)]
    btc_ret = lambda s: (btc_now / coins[at(btc.recv, now - s * SEC)] - 1) * mid / u
    count = lambda s: np.log1p(b - np.searchsorted(t.recv, now - s * SEC, side="right"))
    since = lambda times: np.log1p(np.clip(now - times[at(times, now)], 0, None) / SEC)
    sizes = (q.bid_sz - q.ask_sz) / (q.bid_sz + q.ask_sz)
    columns = [
        *best,
        *(_decayed(x, 0.3) for x in best),
        *(_decayed(x, 0.04) for x in best),
        *(trade, _decayed(trade, 0.2), _decayed(trade, 0.05)),
        *(_decayed(small, 0.2), _decayed(small, 0.05), small),
        *(_decayed(np.abs(small), 0.03), impact, _decayed(np.abs(jump), 0.03), jump),
        *(sizes[i], ret(30), ret(300), btc_ret(1), btc_ret(5), btc_ret(30), btc_ret(300)),
        *(count(5), count(60), since(t.recv), since(q.recv)),
        *(np.broadcast_to(u / mid * 1e4, mid.shape), np.zeros_like(mid)),
    ]
    return np.stack(columns, -1)[:, WARM_UP:].astype(np.float32), unit, top


def _slice(rows, begin: int, end: int):
    a, b = np.searchsorted(rows.ts, begin, side="right") - 1, np.searchsorted(rows.ts, end, side="right")
    return type(rows)(*(x[max(a, 0) : b] for x in rows))


def _clear(starts: np.ndarray, gaps: Sequence[tuple[int, int]]) -> np.ndarray:
    """Which windows touch no gap, counting the history behind them and the time after."""
    begin, end = starts - BEFORE * SEC, starts + (SECONDS + AFTER) * SEC
    ok = np.ones(len(starts), bool)
    for a, b in gaps:
        ok &= (b < begin) | (a > end)
    return ok


def cut(
    coin: str,
    day: Day,
    btc: Day,
    starts: Sequence[int],
    funding: np.ndarray,
    info_delay_us: int | None = None,
) -> list[Window]:
    """Windows beginning at `starts`, leaving out any that touch a gap or run off the data."""
    if info_delay_us is not None and not 0 <= info_delay_us <= MAX_INFO_DELAY_US:
        raise ValueError(f"information delay must be 0 to {MAX_INFO_DELAY_US} microseconds")
    q, t = _tape(day, info_delay_us)
    b, _ = _tape(btc, info_delay_us)
    if min(len(q.ts), len(t.ts), len(b.ts)) == 0:
        return []
    starts = np.asarray(starts, np.int64)
    inside = starts - BEFORE * SEC >= max(q.recv[0], b.recv[0])
    inside &= starts + (SECONDS + AFTER) * SEC <= min(q.ts[-1], b.ts[-1])
    starts = starts[inside & _clear(starts, [*day.gaps, *btc.gaps])]
    if not len(starts):
        return []
    seen, unit, top = _see(q, t, b, starts)
    typical = int(np.median(q.recv - q.ts)) if info_delay_us is None else info_delay_us
    delay = int(np.clip(typical, 0, MAX_INFO_DELAY_US))
    seen[..., NAMES.index("info_delay")] = delay / SEC
    out = []
    for k, start in enumerate(starts.tolist()):
        end = start + (SECONDS + AFTER) * SEC
        dollars = min(NOTIONAL, max(SMALLEST, SHARE_OF_TOP * top[k]))
        price = (q.bid + q.ask)[at(q.recv, start)] / 2
        paid = funding[(funding[:, 0] > start) & (funding[:, 0] <= end)] if len(funding) else funding
        events = _slice(q, start - 5 * SEC, end), _slice(t, start - 5 * SEC, end)
        w = Window(coin, start, unit[k], dollars / price, sz_decimals(coin), seen[k], *events, paid, delay)
        out.append(w)
    return out


# --- finding windows in stored days ---


RATES_A_DAY = 23  # hourly funding rates needed for a day to count


def midnight(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * SEC


def back_to_back(begin: int, end: int) -> np.ndarray:
    return np.arange(begin + BEFORE * SEC, end - (SECONDS + AFTER) * SEC + 1, SECONDS * SEC)


def _live_day(coin: str, day: date, root: Path, reason: str | None = None) -> Day:
    """A finished recorded day, kept by coin because the recording mixes all coins together."""
    if datetime.now(UTC) < datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(days=1, minutes=5):
        raise ValueError(f"{day} is not over yet")
    base = root / "data/windows/live" / str(day)
    paths = [base / f"{coin}.{x}" for x in ("quotes.parquet", "trades.parquet", "json")]
    if not paths[2].exists():
        x = load_day(coin, day, "live", reason, root)
        base.mkdir(parents=True, exist_ok=True)
        # several processes may do this at once, so files appear whole, the json last
        fresh = [p.with_name(f"{os.getpid()}-{p.name}.part") for p in paths]
        x.quotes.write_parquet(fresh[0])
        x.trades.write_parquet(fresh[1])
        fresh[2].write_text(json.dumps({"dropped": x.dropped, "usable": x.usable, "gaps": x.gaps}))
        for part, path in zip(fresh, paths):
            part.replace(path)
        return x
    facts = json.loads(paths[2].read_text())
    gaps = [tuple(g) for g in facts["gaps"]]
    return Day(pl.read_parquet(paths[0]), pl.read_parquet(paths[1]), facts["dropped"], facts["usable"], gaps)


def funding_rates(coin: str, root: Path = Path(".")) -> np.ndarray:
    rows = json.loads((root / f"data/funding/{coin}.json").read_text())
    return np.array(rows, float).reshape(-1, 2)


def windows(
    coin: str,
    day: date,
    source: Literal["tardis", "live"],
    seed: int,
    count: int | None = None,
    info_delay_us: int | None = None,
    root: Path = Path("."),
    reason: str | None = None,
) -> list[Window]:
    """`count` windows at random times, or back to back over the whole day if `count` is None."""
    if coin not in _config("coins")["train"]:
        check_access(coin, day, reason, root)  # held-out windows belong to the final test
    load = (
        (lambda c: _live_day(c, day, root, reason))
        if source == "live"
        else (lambda c: load_day(c, day, source, root=root))
    )
    x, btc = load(coin), load("BTC")
    if not (x.usable and btc.usable):
        return []
    begin = midnight(day)
    if count is None:
        starts = back_to_back(begin, begin + DAY_US)
    else:
        rng = np.random.default_rng([seed, zlib.crc32(f"{coin} {day}".encode())])
        starts = np.sort(rng.integers(begin + BEFORE * SEC, begin + DAY_US - (SECONDS + AFTER) * SEC, count))
    rates = funding_rates(coin, root)
    covered = (rates[:, 0] >= begin) & (rates[:, 0] < begin + DAY_US)
    if covered.sum() < RATES_A_DAY:
        raise ValueError(f"funding rates for {coin} on {day} are missing: fetch them first")
    return cut(coin, x, btc, starts, rates, info_delay_us)


def history_days(root: Path = Path(".")) -> list[date]:
    names = sorted(p.name.removesuffix(".csv.gz") for p in (root / "data/btc").glob("*.csv.gz"))
    return [date(int(n[:4]), int(n[5:]), 1) for n in names]


# --- funding rates ---


def fetch_funding(
    names: Sequence[str], days: Sequence[date], root: Path = Path("."), reason: str | None = None
) -> None:
    """Public hourly rates, one request per coin and day, well under the exchange's limit."""
    folder = root / "data/funding"
    folder.mkdir(parents=True, exist_ok=True)
    for coin in names:
        check_access(coin, date(2025, 7, 1), reason, root)
        path = folder / f"{coin}.json"
        rows = {int(a): b for a, b in json.loads(path.read_text())} if path.exists() else {}
        for day in days:
            begin = midnight(day)
            if sum(begin <= a < begin + DAY_US for a in rows) >= RATES_A_DAY:
                continue
            ask = {"type": "fundingHistory", "coin": coin, "startTime": begin // 1000}
            ask["endTime"] = (begin + DAY_US) // 1000 - 1
            request = urllib.request.Request(
                "https://api.hyperliquid.xyz/info",
                json.dumps(ask).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=30) as reply:
                rows |= {int(r["time"]) * 1000: float(r["fundingRate"]) for r in json.load(reply)}
            time.sleep(1.5)
        path.write_text(json.dumps(sorted(rows.items())))
        print(coin, len(rows), flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["funding", *more]:
            fetch_funding(_config("coins")["train"], [*history_days(), *map(date.fromisoformat, more)])
        case _:
            sys.exit(__doc__)
