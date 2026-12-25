"""The fast replay: exact expected results on recorded markets, differentiable, for training.

A recorded market does not react to us. So for every second, side and distance we can work out
beforehand whether a quote would fill, and what it would earn. The maker's expected score then
follows exactly by stepping through every inventory it could hold. The rules are the referee's,
strict fills only; `tests/test_replay.py` checks that the two agree.

An inventory state has three parts: what we know we hold, and whether there is a sale or a purchase
we have not heard of yet.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import logsigmoid

from skew.data import tick_size
from skew.referee import GRID, LEVELS, Fees
from skew.views import CAP
from skew.windows import NAMES, ORDER_DELAY_US, SEC, SECONDS, Window, at

NONE, KNOWN, LATE = 0, 1, 2  # no fill, a fill heard of by the next decision, one heard of later


@dataclass
class Batch:
    """Money is in basis points of the price at the start of the window."""

    seen: Tensor  # [window, second, NAMES]
    when: Tensor  # [window, second, side, distance]: NONE, KNOWN or LATE. Sides are ask, bid
    gain: Tensor  # same shape: fill price against the middle at the end of the second
    move: Tensor  # [window, second]: how far the middle moves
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
        "sell": (mids[start] - q.bid[start] * (1 - fee)) * scale,
        "buy": (q.ask[start] * (1 + fee) - mids[start]) * scale,
        "funding": funding,
        "spread_bps": np.float32(w.seen[0, NAMES.index("spread_bps")]),
    }


def outcomes(windows: Sequence[Window], order_delay_us: int = ORDER_DELAY_US, fees: Fees = Fees()) -> Batch:
    rows = [_one(w, order_delay_us, fees) for w in windows]
    stack = lambda name: torch.from_numpy(np.stack([r[name] for r in rows]))
    whole = {f.name: stack(f.name) for f in fields(Batch)}
    return Batch(**{k: v if v.dtype == torch.uint8 else v.float() for k, v in whole.items()})


def part(b: Batch, which, seconds: slice = slice(None)) -> Batch:
    """Some windows, and some of their seconds."""
    pick = lambda x: x[which] if x.ndim == 1 else x[which][:, seconds]
    return Batch(*(pick(getattr(b, f.name)) for f in fields(Batch)))


# --- stepping through inventories ---


def _build_states():
    """Where every state goes, for hedging or not, and each result on the ask and on the bid."""
    known, sale, purchase = (x.flatten() for x in torch.meshgrid(
        torch.arange(-CAP, CAP + 1), torch.arange(2), torch.arange(2), indexing="ij"
    ))  # fmt: skip
    truth = known - sale + purchase
    cut = torch.stack([torch.zeros_like(known), torch.where(truth * known > 0, known.sign(), 0)], 1)
    k = known[:, None] - cut
    can_sell = (sale[:, None] == 0) & (k > -CAP)
    can_buy = (purchase[:, None] == 0) & (k < CAP)
    after = (k + (purchase - sale)[:, None])[:, :, None, None].expand(-1, -1, 3, 3)
    sold, bought = torch.meshgrid(torch.arange(3), torch.arange(3), indexing="ij")
    after = (after - (sold == KNOWN).long() + (bought == KNOWN).long()).clamp(-CAP, CAP)
    to = (after + CAP) * 4 + (sold == LATE).long() * 2 + (bought == LATE).long()
    return known, truth[:, None] - cut, cut, can_sell, can_buy, to


KNOWN_AT, HOLDS, CUT, CAN_SELL, CAN_BUY, GOES_TO = _build_states()
STATES = len(KNOWN_AT)  # 13 known inventories, times 4
SETTLED = (torch.arange(LEVELS)) * 4  # the states with nothing unheard of
START = CAP * 4  # flat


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


def _terms(table: Tensor, b: Batch):
    """Per [window, second, state, hedged]: chances for the ask and the bid, and expected money."""
    if table.shape != (*b.move.shape, LEVELS, 5):
        raise ValueError("the table must be [window, second, 13, 5]")
    row = KNOWN_AT + CAP
    nothing = torch.tensor([1.0, 0.0, 0.0], dtype=table.dtype)
    chances, money = [], 0.0
    for k, can in enumerate((CAN_SELL, CAN_BUY)):
        p, g = _side(table, b, k)
        chances.append(torch.where(can[..., None], p[:, :, row, None], nothing))
        money = money + g[:, :, row, None] * can
    held = (b.move - b.funding).to(table.dtype)
    money = money + held[:, :, None, None] * HOLDS
    price = torch.where(CUT > 0, b.sell[:, :, None, None], 0) + torch.where(
        CUT < 0, b.buy[:, :, None, None], 0
    )
    hedge = torch.sigmoid(table[:, :, row, 2]) * (CUT[:, 1] != 0)
    return chances, money - price, hedge


def value(table: Tensor, b: Batch, bonus: Tensor, risk: float) -> Tensor:
    """Expected profit in basis points, plus `bonus` for every fill, minus `risk` per second for
    inventory squared (in spreads). One number for each starting inventory: [window, 13]."""
    (ask, bid), money, hedge = _terms(table, b)
    bonus = bonus.to(table.dtype)[:, None, None, None]
    money = money + bonus * (2 - ask[..., NONE] - bid[..., NONE])
    money = money - risk * b.spread_bps[:, None, None, None] * HOLDS**2
    both = (ask[..., None] * bid[..., None, :]).flatten(-2)  # nine results
    to = GOES_TO.flatten()
    later = torch.zeros(len(table), STATES, dtype=table.dtype)
    for s in reversed(range(table.shape[1])):
        ahead = (later[:, to].view(len(table), STATES, 2, 9) * both[:, s]).sum(-1) + money[:, s]
        later = ahead[..., 0] + hedge[:, s] * (ahead[..., 1] - ahead[..., 0])
    return later[:, SETTLED]


@torch.no_grad()
def summary(table: Tensor, b: Batch) -> dict[str, Tensor]:
    """Exact expected fills, hedges, profit and average inventory size, starting flat."""
    (ask, bid), money, hedge = _terms(table, b)
    both = (ask[..., None] * bid[..., None, :]).flatten(-2)
    n = len(table)
    here = torch.zeros(n, STATES, dtype=table.dtype)
    here[:, START] = 1
    out = {k: torch.zeros(n, dtype=table.dtype) for k in ("fills", "hedges", "profit", "held")}
    to = GOES_TO.flatten()
    for s in range(table.shape[1]):
        chance = torch.stack([here * (1 - hedge[:, s]), here * hedge[:, s]], -1)
        out["hedges"] += chance[..., 1].sum(1)
        out["profit"] += (chance * money[:, s]).sum((1, 2))
        out["fills"] += (chance * (2 - ask[:, s, ..., NONE] - bid[:, s, ..., NONE])).sum((1, 2))
        out["held"] += (chance * HOLDS.abs()).sum((1, 2)) / table.shape[1]
        here = torch.zeros_like(here).index_add_(1, to, (chance[..., None] * both[:, s]).flatten(1))
    return out
