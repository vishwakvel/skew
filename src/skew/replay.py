"""The fast replay: exact expected results on recorded markets, differentiable, for training.

A recorded market does not react to us. So for every second, side and distance we can work out
beforehand whether a quote would fill, and what it would earn. The maker's expected score then
follows exactly by stepping through every inventory it could hold. The rules are the referee's,
strict fills only; `tests/test_replay.py` checks that the two agree.

An inventory state has three parts: what we know we hold, and whether there is a sale or a purchase
we have not heard of yet.
"""

import ctypes
import os
import subprocess
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, fields
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import logsigmoid

from skew.data import tick_size
from skew.referee import GRID, LEVELS, Fees
from skew.views import CAP
from skew.windows import MAX_INFO_DELAY_US, NAMES, ORDER_DELAY_US, SEC, SECONDS, Window, at, windows

NONE, KNOWN, LATE = 0, 1, 2  # no fill, a fill heard of by the next decision, one heard of later


@dataclass
class Batch:
    """Money is in basis points of the price at the start of the window."""

    seen: Tensor  # [window, second, NAMES]
    when: Tensor  # [window, second, side, distance]: NONE, KNOWN or LATE. Sides are ask, bid
    gain: Tensor  # same shape: fill price against the middle at the end of the second
    move: Tensor  # [window, second]: how far the middle moves
    stale: Tensor  # how far it already is, when quotes land, from the middle they were set around
    sell: Tensor  # what it costs to sell one unit into the book, taker fee included
    buy: Tensor
    funding: Tensor  # paid on each unit held long
    spread_bps: Tensor  # [window]: the typical spread


def _legal(px: np.ndarray, decimals: int, side: int) -> np.ndarray:
    """`data.legal_price` for arrays."""
    low, high = px.min(), px.max()
    tick = tick_size(low, decimals)
    if tick != tick_size(high, decimals):  # the price crossed a power of ten
        tick = np.vectorize(tick_size)(px, decimals)
    n = px / tick
    n = np.ceil(n - 1e-12 * n) if side > 0 else np.floor(n + 1e-12 * n)
    return n * tick


def _one(w: Window, order_delay_us: int, fees: Fees) -> dict[str, np.ndarray]:
    q, t = w.quotes, w.trades
    if w.fill_delay + order_delay_us > SEC:
        raise ValueError("a fill must be known within two decisions")
    edges = w.start + order_delay_us + np.arange(SECONDS + 1) * SEC  # when decisions land
    mids = (q.bid + q.ask) / 2
    scale = 1e4 / mids[at(q.ts, w.start)]
    book = at(q.ts, edges)
    mid = mids[book]
    a, b = np.searchsorted(q.ts, edges[[0, -1]], side="right")
    c, d = np.searchsorted(t.ts, edges[[0, -1]], side="right")
    lands = q.recv + order_delay_us  # when a quote moved by each piece of news lands

    when = np.zeros((SECONDS, 2, len(GRID)), np.uint8)
    gain = np.zeros((SECONDS, 2, len(GRID)), np.float32)
    for k, side in enumerate((1, -1)):  # +1 our ask, -1 our bid
        opposite = q.bid if side > 0 else q.ask
        ours = np.arange(c, d)[t.side[c:d] == side]
        time = np.concatenate([q.ts[a:b], t.ts[ours]])
        reach = np.concatenate([opposite[a:b], t.px[ours]])
        traded = np.repeat([False, True], [b - a, len(ours)])
        order = np.lexsort((traded, time))
        time, reach, traded = time[order], reach[order], traded[order]
        if not len(time):  # nothing happened, so nothing filled
            continue
        n = np.searchsorted(edges, time, side="left") - 1
        news = np.maximum(np.searchsorted(lands, time, side="left") - 1, 0)
        price = _legal(mids[news][:, None] + side * GRID * w.unit, w.decimals, side)
        hair = 1e-9 * price
        beyond = side * (reach[:, None] - price)
        there = np.where(traded[:, None], beyond > hair, beyond >= -hair)
        # post-only: a quote that crossed the book when it landed was rejected
        landed = opposite[at(q.ts, np.maximum(lands[news], edges[n]))]
        there &= side * (price - landed[:, None]) > hair
        heard = time + w.fill_delay <= edges[n + 1] - order_delay_us
        for j in range(len(GRID)):
            hits = np.nonzero(there[:, j])[0]
            seconds, first = np.unique(n[hits], return_index=True)
            hits = hits[first]
            when[seconds, k, j] = np.where(heard[hits], KNOWN, LATE)
            gain[seconds, k, j] = side * (price[hits, j] - mid[seconds + 1]) * scale

    funding = np.zeros(SECONDS)
    for moment, rate in w.funding:
        if edges[0] < moment <= edges[-1]:
            funding[np.searchsorted(edges, moment, side="left") - 1] += rate * mids[at(q.ts, moment)] * scale
    fee = fees.taker / 1e4
    start = book[:-1]
    return {
        "seen": w.seen,
        "when": when,
        "gain": gain,
        "move": np.diff(mid) * scale,
        "stale": (mid[:-1] - mids[at(q.recv, edges[:-1] - order_delay_us)]) * scale,
        "sell": (mids[start] - q.bid[start] * (1 - fee)) * scale,
        "buy": (q.ask[start] * (1 + fee) - mids[start]) * scale,
        "funding": funding,
        "spread_bps": np.float32(w.seen[0, NAMES.index("spread_bps")]),
    }


def outcomes(found: Sequence[Window], order_delay_us: int = ORDER_DELAY_US, fees: Fees = Fees()) -> Batch:
    rows = [_one(w, order_delay_us, fees) for w in found]
    stack = lambda name: torch.from_numpy(np.stack([r[name] for r in rows]))
    whole = {f.name: stack(f.name) for f in fields(Batch)}
    return Batch(**{k: v if v.dtype == torch.uint8 else v.float() for k, v in whole.items()})


def part(b: Batch, which, seconds: slice = slice(None)) -> Batch:
    """Some windows, and some of their seconds."""
    pick = lambda x: x[which] if x.ndim == 1 else x[which][:, seconds]
    return Batch(*(pick(getattr(b, f.name)) for f in fields(Batch)))


# --- sets of windows ---


def _collect(job: tuple) -> Batch | None:
    torch.set_num_threads(1)
    coin, day, source, seed, count, random_delay, info_delay, order_delay = job
    if not random_delay:
        found = windows(coin, day, source, seed, count, info_delay)
    else:  # four different delays a coin-day
        rng, each = np.random.default_rng([seed, day.toordinal(), *coin.encode()]), count // 4
        delays = rng.integers(0, MAX_INFO_DELAY_US + 1, 4).tolist()
        found = [w for k, d in enumerate(delays) for w in windows(coin, day, source, seed + k, each, d)]
    return outcomes(found, order_delay) if found else None


def collect(
    days: dict[date, Sequence[str]],
    source: str,
    seed: int,
    count: int | None,
    random_delay: bool = False,
    info_delay_us: int | None = None,
    order_delay_us: int = ORDER_DELAY_US,
    workers: int = 6,
) -> tuple[Batch, list[tuple[str, str]]]:
    """Every window of the given days and coins, and the (coin, day) each came from."""
    jobs = [
        (c, d, source, seed, count, random_delay, info_delay_us, order_delay_us)
        for d, coins in days.items()
        for c in coins
    ]
    with ProcessPoolExecutor(workers) as pool:
        parts = [(j, b) for j, b in zip(jobs, pool.map(_collect, jobs, chunksize=4)) if b is not None]
    labels = [(j[0], j[1].isoformat()) for j, b in parts for _ in range(len(b.move))]
    return join([b for _, b in parts]), labels


def join(batches: Sequence[Batch]) -> Batch:
    return Batch(*(torch.cat([getattr(b, f.name) for b in batches]) for f in fields(Batch)))


def store(path: Path, b: Batch, labels: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_suffix(".part")
    torch.save({"batch": vars(b), "labels": labels}, fresh)
    fresh.replace(path)


def fetch(path: Path) -> tuple[Batch, list[tuple[str, str]]]:
    """Read from disk as needed, so that many processes can share one copy."""
    saved = torch.load(path, weights_only=True, mmap=True)
    return Batch(**saved["batch"]), [tuple(x) for x in saved["labels"]]


# --- stepping through inventories ---


@cache
def _sweep(kind: torch.dtype):
    """The inner loop, compiled once from sweep.c for floats or doubles."""
    source, real = Path(__file__).with_name("sweep.c"), "float" if kind == torch.float32 else "double"
    name = f"skew_{zlib.crc32(source.read_bytes()):08x}_{real}_{os.getuid()}.so"
    built = source.with_name("__pycache__") / name
    if not built.exists():
        built.parent.mkdir(exist_ok=True)
        fresh = built.with_suffix(f".{os.getpid()}")
        flags = ["-O3", "-shared", "-fPIC", f"-DREAL={real}"]
        subprocess.run(["cc", *flags, str(source), "-o", str(fresh)], check=True)
        fresh.replace(built)  # several processes may get here at once
    run = ctypes.CDLL(str(built)).sweep
    many = ctypes.c_void_p
    run.argtypes = [ctypes.c_int64] * 2 + [many] * 11 + [ctypes.c_double] + [many] * 4
    return run


def _side(table: Tensor, b: Batch, k: int) -> tuple[Tensor, Tensor]:
    """For one side and each known inventory: chances of [none, known, late], and the expected gain."""
    grid = torch.tensor(GRID, dtype=table.dtype)
    distance = table[..., k].clamp(GRID[0], GRID[-1])
    j = torch.searchsorted(grid, distance.detach().contiguous(), right=True).clamp(1, len(GRID) - 1)
    far = (distance - grid[j - 1]) / (grid[j] - grid[j - 1])
    on = logsigmoid(-table[..., 3 + k]).exp()
    near, far = on * (1 - far), on * far
    when, gain = b.when[:, :, k].to(table.dtype), b.gain[:, :, k].to(table.dtype)
    pick = lambda x: near * x.gather(-1, j - 1) + far * x.gather(-1, j)
    early, late = pick((when == KNOWN).to(table.dtype)), pick((when == LATE).to(table.dtype))
    return torch.stack([1 - early - late, early, late], -1), pick(gain)


def _parts(table: Tensor, b: Batch) -> tuple[Tensor, ...]:
    """Each side's chances and gains, and the chance of hedging, by known inventory."""
    if table.shape != (*b.move.shape, LEVELS, 5):
        raise ValueError("the table must be [window, second, 13, 5]")
    ask, sold = _side(table, b, 0)
    bid, bought = _side(table, b, 1)
    return ask, bid, sold, bought, torch.sigmoid(table[..., 2])


def _run(parts, b: Batch, bonus: Tensor, risk: float, start: Tensor | None = None, slopes=None, totals=None):
    """Values of every starting inventory, [window, 13]. Windows are shared out between threads."""
    kind, (n, seconds) = parts[0].dtype, b.move.shape
    ready = [x.detach().to(kind).contiguous() for x in (*parts, b.move, b.sell, b.buy, b.funding)]
    ready += [x.detach().to(kind).contiguous() for x in (b.spread_bps, bonus)]
    if any(len(x) != n for x in ready):
        raise ValueError("one row per window is needed")
    values = torch.zeros(n, LEVELS, dtype=torch.float64)
    begin = None if start is None else start.to(torch.float64).contiguous()
    run, at_row = _sweep(kind), lambda x, k: None if x is None else x[k:].data_ptr()

    def share(k: int, m: int) -> int:
        each = None if slopes is None else (ctypes.c_void_p * 5)(*(x[k:].data_ptr() for x in slopes))
        first = None if begin is None else begin.data_ptr()
        rows = [x[k:].data_ptr() for x in ready]
        return run(m, seconds, *rows, risk, first, values[k:].data_ptr(), each, at_row(totals, k))

    size = -(-n // torch.get_num_threads())
    jobs = [(k, min(size, n - k)) for k in range(0, n, size)]
    with ThreadPoolExecutor(len(jobs)) as pool:
        if any(pool.map(share, *zip(*jobs))):
            raise MemoryError("the replay ran out of memory")
    return values.to(kind)


@torch.no_grad()
def value(table: Tensor, b: Batch, bonus: Tensor, risk: float) -> Tensor:
    """Expected profit in basis points, plus `bonus` for every fill, minus `risk` per second for
    inventory squared (in spreads). One number for each starting inventory: [window, 13]."""
    return _run(_parts(table, b), b, bonus, risk)


def objective(table: Tensor, b: Batch, bonus: Tensor, risk: float, start: Tensor) -> Tensor:
    """Average value over windows, starting from inventories with chances `start` [13].

    The gradient is exact. It comes from how likely each state is and what follows it, because
    tracing every step would be far slower.
    """
    parts = _parts(table, b)
    slopes = [torch.zeros_like(x) for x in parts]
    total = (_run(parts, b, bonus, risk, start, slopes) * start.to(table.dtype)).sum()
    surrogate = sum((x * g).sum() for x, g in zip(parts, slopes))
    return (surrogate + (total - surrogate).detach()) / len(table)


@torch.no_grad()
def summary(table: Tensor, b: Batch) -> dict[str, Tensor]:
    """Exact expected fills, hedges, profit and average inventory size, starting flat."""
    totals, flat = torch.zeros(len(table), 4, dtype=torch.float64), torch.zeros(LEVELS)
    flat[CAP] = 1
    _run(_parts(table, b), b, torch.zeros(len(table)), 0.0, flat, totals=totals)
    return dict(zip(("fills", "hedges", "profit", "held"), totals.to(table.dtype).unbind(1)))
