"""The referee: plays one maker through one real window, event by event. Every reported number on
real data comes from here. The fast replay used for training must agree with it.

How it works, in exchange time:
- A decision made at second n lands `order_delay_us` later. Between decisions the quotes follow the
  latest middle price that has reached us, at the distances chosen for that second.
- Quotes are post-only, so one that would cross the book when it lands is rejected.
- Each side can fill once per decision. Until we hear about a fill we cannot replace that order,
  so that side stays empty, and the maker still acts on the inventory it knows about.
- Events in the same microsecond are taken in the order that is worse for us: the market first.
"""

from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from skew.data import legal_price
from skew.views import CAP
from skew.windows import ORDER_DELAY_US, SEC, SECONDS, Window, at

LEVELS = 2 * CAP + 1
GRID = np.array([0, 0.1, 0.25, 0.4, 0.55, 0.75, 1, 1.5, 2.5, 4, 7, 12.0])  # distances, in spreads
MARKS = (5, 60, 300)  # seconds after a fill
FREE_REQUESTS_A_DOLLAR = 1.0  # the exchange gives one request per dollar traded
QUOTE, TRADE, FUNDING, REPRICE, DECIDE = range(5)  # order within one microsecond

Fill = namedtuple("Fill", "time side price second")  # side: -1 we sold, +1 we bought


@dataclass(frozen=True)
class Fees:
    taker: float = 4.5  # bps, charged on every hedge
    maker: float = 1.5  # bps, reported beside the profit because it is the same per fill for everyone
    request: float = 0.0005  # dollars for each request beyond the free ones, charged over a whole test


@dataclass
class Result:
    """Money is in basis points of one quote's value at the start of the window."""

    fills: int = 0
    hedges: int = 0
    requests: int = 0
    dollars: float = 0.0  # traded, hedges included
    profit: float = 0.0  # everything but maker fees and request charges
    captured: float = 0.0  # fill price against the middle at that moment
    carried: float = 0.0  # price moves on inventory
    hedge_spread: float = 0.0
    taker_fees: float = 0.0
    maker_fees: float = 0.0
    funding: float = 0.0
    held: float = 0.0  # average size of inventory over time, in quotes
    most_held: int = 0
    end_inventory: int = 0
    closing: float = 0.0  # what selling or buying back that inventory at once would cost: not in the profit
    log: list[Fill] = field(default_factory=list)
    after: dict[int, list[float]] = field(default_factory=dict)  # profit of each fill, seconds later
    orders: list[tuple[int, int, float]] = field(default_factory=list)


def request_cost(requests: int, dollars: float, price: float = Fees.request) -> float:
    """Dollars owed for requests beyond the allowance that trading earns."""
    return max(0.0, requests - FREE_REQUESTS_A_DOLLAR * dollars) * price


def steady(distance: float, hedge: bool = False) -> np.ndarray:
    """A table that always quotes the same distance: [second, known inventory, action]."""
    table = np.zeros((SECONDS, LEVELS, 5))
    table[..., :2] = distance
    table[..., 2] = 50.0 if hedge else -50.0
    table[..., 3:] = -50.0
    return table


class _Order:
    """One side's quote: -1 the ask, +1 the bid."""

    def __init__(self, side: int):
        self.side = side
        self.price: float | None = None  # what we last sent
        self.resting = False
        self.ahead = 0.0  # size in front of us, for the middle rule
        self.wanted = False
        self.distance = 0.0
        self.filled_at: int | None = None  # a fill we have not heard of yet


def replay(
    window: Window,
    table: np.ndarray,
    seed: int = 0,
    fills: str = "strict",
    order_delay_us: int = ORDER_DELAY_US,
    fees: Fees = Fees(),
    keep_orders: bool = False,
) -> Result:
    """`table` holds, for each second and each inventory we may believe we hold, the ask and bid
    distances and the logits of hedging and of switching each side off."""
    if table.shape != (SECONDS, LEVELS, 5) or not np.isfinite(table).all():
        raise ValueError("the table must be [400, 13, 5] and finite")
    if fills not in ("strict", "middle", "generous"):
        raise ValueError(f"unknown fill rule {fills!r}")
    if window.fill_delay + order_delay_us > SEC:
        raise ValueError("a fill must be known within two decisions")
    w, q, t, out = window, window.quotes, window.trades, Result()
    rng = np.random.default_rng([seed, w.start % 2**32])
    luck = rng.random((SECONDS, 5))  # the same luck for every maker on this window
    first, last = w.start + order_delay_us, w.start + SECONDS * SEC + order_delay_us
    mids = (q.bid + q.ask) / 2
    scale = 1e4 / mids[at(q.ts, w.start)]

    events = [(int(x), QUOTE, k) for k, x in enumerate(q.ts) if first < x <= last]
    events += [(int(x), TRADE, k) for k, x in enumerate(t.ts) if first < x <= last]
    events += [(int(x), FUNDING, r) for x, r in w.funding if first < x <= last]
    events += [(first + n * SEC, DECIDE, n) for n in range(SECONDS)]
    events += [
        (int(x) + order_delay_us, REPRICE, k)
        for k, x in enumerate(q.recv)
        if first < x + order_delay_us <= last
    ]
    events.sort(key=lambda e: e[:2])

    ask, bid = sides = _Order(-1), _Order(1)
    held = known = 0
    cash = 0.0
    second = -1
    book, heard = at(q.ts, first), at(q.recv, w.start)  # the true book, and the one we know
    clock, held_time = first, 0.0

    def filled(o: _Order, now: int) -> None:
        nonlocal held, cash
        held += o.side
        cash -= o.side * o.price
        out.fills += 1
        out.dollars += o.price * w.size
        out.maker_fees += fees.maker * o.price * scale / 1e4
        out.captured += o.side * (mids[book] - o.price) * scale
        out.log.append(Fill(now, o.side, o.price, second))
        o.resting, o.price, o.wanted, o.filled_at = False, None, False, now

    def place(o: _Order, now: int) -> None:
        """Send this side's quote if it changed."""
        if not o.wanted:
            return
        price = legal_price(mids[heard] - o.side * o.distance * w.unit, w.decimals, -o.side)
        if price == o.price:
            if not o.resting:  # rejected before: it can rest once the book has moved away
                o.resting = price > q.bid[book] if o.side < 0 else price < q.ask[book]
            return
        o.price = price
        out.requests += 1
        if keep_orders:
            out.orders.append((now, o.side, price))
        o.resting = price > q.bid[book] if o.side < 0 else price < q.ask[book]
        touch, size = (q.ask[book], q.ask_sz[book]) if o.side < 0 else (q.bid[book], q.bid_sz[book])
        better = (touch - price) * -o.side  # above 0: we improve on the best price
        o.ahead = 0.0 if better > 0 else size if better == 0 else np.inf

    for now, kind, k in events:
        held_time += abs(held) * (now - clock)
        clock = now
        if kind == QUOTE:
            out.carried += held * (mids[k] - mids[book]) * scale
            book = k
            for o in sides:
                if o.resting and (q.bid[k] >= o.price if o.side < 0 else q.ask[k] <= o.price):
                    filled(o, now)
        elif kind == TRADE:
            o = ask if t.side[k] > 0 else bid
            if o.resting:
                beyond = (t.px[k] - o.price) * -o.side
                through, touched = beyond > 1e-9 * o.price, abs(beyond) <= 1e-9 * o.price
                if touched:
                    o.ahead -= t.sz[k]
                queue_gone = touched and o.ahead <= 1e-9
                if through or (touched and fills == "generous") or (queue_gone and fills == "middle"):
                    filled(o, now)
        elif kind == FUNDING:
            out.funding += held * k * 1e4 * mids[book] * scale / 1e4
        elif kind == DECIDE:
            second, decided = k, now - order_delay_us
            for o in sides:  # what we have heard by now
                if o.filled_at is not None and o.filled_at + w.fill_delay <= decided:
                    known, o.filled_at = known + o.side, None
            row = table[k, known + CAP]
            chance = 1 / (1 + np.exp(-np.clip(row[2:], -60, 60)))
            if known and luck[k, 0] < chance[0]:
                way = -int(np.sign(known))
                out.requests += 1
                if held * known > 0:  # reduce-only: rejected if a fill we have not heard of made us flat
                    price = q.bid[book] if way < 0 else q.ask[book]
                    held, cash = held + way, cash - way * price
                    known += way
                    out.hedges += 1
                    out.dollars += price * w.size
                    out.hedge_spread += abs(price - mids[book]) * scale
                    out.taker_fees += fees.taker * price * scale / 1e4
            for n, o in enumerate(sides):
                was = o.wanted and o.price is not None
                room = known > -CAP if o.side < 0 else known < CAP
                o.wanted = bool(room and o.filled_at is None and luck[k, 1 + n] >= chance[1 + n])
                if o.wanted:
                    d = np.clip(row[n], GRID[0], GRID[-1])
                    j = min(np.searchsorted(GRID, d, side="right"), len(GRID) - 1)
                    share = (d - GRID[j - 1]) / (GRID[j] - GRID[j - 1])
                    o.distance = GRID[j] if luck[k, 3 + n] < share else GRID[j - 1]
                    place(o, now)
                elif was:
                    out.requests += 1  # a cancel
                    o.price, o.resting = None, False
        else:
            heard = k
            for o in sides:
                place(o, now)
        out.most_held = max(out.most_held, abs(held))

    out.held = held_time / (last - first)
    out.end_inventory = held
    end, touch = mids[book], q.bid[book] if held > 0 else q.ask[book]
    out.closing = abs(held) * (abs(touch - end) + fees.taker * touch / 1e4) * scale
    out.profit = (cash + held * end) * scale - out.taker_fees - out.funding
    for s in MARKS:
        out.after[s] = [
            float(f.side * (mids[at(q.ts, f.time + s * SEC)] - f.price) / f.price * 1e4) for f in out.log
        ]
    return out
