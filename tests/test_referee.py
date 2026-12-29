import math

import numpy as np
import pytest

from skew import windows as w
from skew.data import legal_price
from skew.referee import Fees, replay, steady

S = 1_000_000
T0 = 1_796_083_200 * S
FREE = Fees(taker=0.0, maker=0.0, request=0.0)


def market(quotes, trades=(), unit=0.02, info=300_000, funding=(), size=1.0):
    """A window from rows of (seconds, bid, ask) and (seconds, side, price). All arrive after `info`."""
    q = np.array([(-5, *quotes[0][1:]), *quotes, (800, *quotes[-1][1:])], float)
    t = np.array(trades, float).reshape(-1, 3)
    ts = T0 + np.round(q[:, 0] * S).astype(np.int64)
    tts = T0 + np.round(t[:, 0] * S).astype(np.int64)
    book = w.Quotes(ts, ts + info, q[:, 1], q[:, 2], np.full(len(q), 5.0), np.full(len(q), 5.0))
    tape = w.Trades(tts, tts + info, t[:, 1], t[:, 2], np.full(len(t), 2.0))
    paid = np.array([(T0 + s * S, r) for s, r in funding], float).reshape(-1, 2)
    return w.Window(
        "HYPE", T0, unit, size, 2, np.zeros((w.SECONDS, len(w.NAMES)), np.float32), book, tape, paid, info
    )


def test_hand_worked_market():
    # Quoting one spread (0.02) from the middle: ask 100.02, bid 99.98 while the book is 99.99/100.01.
    m = market(
        [(0, 99.99, 100.01), (20, 100.03, 100.05), (30, 100.03, 100.05)],
        [(5.5, 1, 100.02), (10.5, 1, 100.03), (15.5, -1, 99.97)],
    )
    r = replay(m, steady(1.0), fees=FREE)
    # 5.5 s only trades at our price; 10.5 s trades through the ask; 15.5 s through the bid;
    # at 20 s the bid jumps past our ask, which is sold 0.01 below the bid
    assert [(round(f.time / S - T0 / S, 1), f.side, round(f.price, 2)) for f in r.log] == [
        *((10.5, -1, 100.02), (15.5, 1, 99.98), (20.0, -1, 100.02)),
    ]
    assert r.fills == 3 and r.end_inventory == -1
    # sold 100.02, bought 99.98, sold 100.02, and still short one at 100.04
    assert r.profit == pytest.approx((100.02 - 99.98 + 100.02 - 100.04) / 100.0 * 1e4, abs=1e-6)
    assert r.after[60] == pytest.approx(
        [(100.02 - 100.04) * 100, (100.04 - 99.98) * 100, -0.02 * 100], rel=1e-3
    )
    assert replay(m, steady(1.0), fills="generous", fees=FREE).log[0].time == T0 + 5.5 * S
    middle = replay(m, steady(1.0), fills="middle", fees=FREE)
    assert middle.log[0].time == T0 + 10.5 * S  # behind the best price, so only a trade through counts


def test_middle_rule_waits_for_the_queue():
    # at the best price behind 5.0: trades of 2.0 fill us only on the third
    m = market([(0, 99.99, 100.01)], [(t + 0.5, 1, 100.01) for t in (5, 6, 7, 8)])
    assert [f.time for f in replay(m, steady(0.4), fills="middle", fees=FREE).log] == [T0 + 7.5 * S]
    assert replay(m, steady(0.4), fees=FREE).fills == 0


def test_hedge_and_fees():
    m = market([(0, 99.99, 100.01)], [(10.5, 1, 100.03)])
    r = replay(m, steady(1.0, hedge=True), fees=Fees(taker=4.5, maker=1.5, request=0.0))
    assert (r.fills, r.hedges, r.end_inventory) == (1, 1, 0)
    # sold at 100.02 and bought back at 100.01. The fill at 10.5 is known at 10.8, so the hedge lands at 11.2
    assert r.profit == pytest.approx((100.02 - 100.01) / 100 * 1e4 - 4.5 * 100.01 / 100, abs=1e-6)
    assert r.maker_fees == pytest.approx(1.5 * 100.02 / 100)  # reported, and not in the profit
    assert r.taker_fees == pytest.approx(4.5 * 100.01 / 100)


def test_closing_what_is_left_costs_half_the_spread_and_the_taker_fee():
    trades = [(10.5, -1, 99.97), (20.5, -1, 99.97)]
    r = replay(market([(0, 99.99, 100.01)], trades), steady(1.0), fees=Fees(taker=4.5))
    assert r.end_inventory == 2  # two quotes to sell at 99.99, a cent below the middle
    assert r.closing == pytest.approx(2 * (1.0 + 4.5 * 0.9999), abs=1e-6)
    sold = replay(market([(0, 99.99, 100.01)], [(10.5, 1, 100.03)]), steady(1.0), fees=Fees(taker=4.5))
    assert sold.closing == pytest.approx(1.0 + 4.5 * 1.0001, abs=1e-6)
    assert replay(market([(0, 99.99, 100.01)]), steady(1.0)).closing == 0


def test_fill_is_unknown_until_it_arrives():
    # Sold at 10.9 s. We hear at 11.2, after the decision at 11, so no ask rests from 11.2 to 12.2
    early = [(10.5, 1, 100.03), (11.5, 1, 100.03)]
    late = [(10.9, 1, 100.03), (11.5, 1, 100.03), (12.5, 1, 100.03)]
    times = lambda trades: [
        round((f.time - T0) / S, 1)
        for f in replay(market([(0, 99.99, 100.01)], trades), steady(1.0), fees=FREE).log
    ]
    assert times(early) == [10.5, 11.5]
    assert times(late) == [10.9, 12.5]


def test_same_timestamp_takes_the_worse_outcome():
    # The price that would move our ask away reaches the exchange in the same microsecond as the trade
    book = [(0, 99.99, 100.01), (10, 100.09, 100.11)]
    moved = market(book, [(10.5, 1, 100.03)], info=300_000)
    assert replay(moved, steady(1.0), fees=FREE).log[0].price == pytest.approx(100.02)
    at_ten = market([(0, 99.99, 100.01), (10.0, 100.00, 100.02)], [(10.5, 1, 100.03)])
    assert replay(at_ten, steady(1.0), fees=FREE).log[0].price == pytest.approx(100.02)
    later = market([(0, 99.99, 100.01), (10.0, 100.00, 100.02)], [(10.500001, 1, 100.03)])
    assert replay(later, steady(1.0), fees=FREE).fills == 0  # now quoting 100.03, and nothing traded through


def test_quote_that_would_cross_is_rejected():
    # The price dips and comes back. Our ask, moved down to 99.96 on stale news, lands at 10.5 under
    # the bid. It must be rejected, not sold at a loss when the book next updates.
    book = [(0, 99.99, 100.01), (10.0, 99.93, 99.95), (10.3, 99.99, 100.01), (10.6, 99.99, 100.01)]
    r = replay(market(book), steady(1.0), fees=FREE)
    assert [(f.time, f.side) for f in r.log] == [(T0 + 10 * S, 1)]  # only the bid, hit by the dip


def test_hedge_is_reduce_only():
    # Bought at 10.5 and known at 11. Sold at 11.0, not yet known, so the hedge finds nothing to cut
    m = market([(0, 99.99, 100.01)], [(10.5, -1, 99.97), (11.0, 1, 100.03)])
    r = replay(m, steady(1.0, hedge=True), fees=FREE)
    assert (r.fills, r.hedges, r.end_inventory) == (2, 0, 0)


def test_news_from_just_before_the_start_still_moves_the_quote():
    m = market([(-1, 99.99, 100.01), (-0.25, 100.00, 100.02)], [(5.5, 1, 100.025)])
    assert replay(m, steady(1.0), fees=FREE).fills == 0  # the ask is at 100.03 by then


def test_funding_charged_once_on_the_hour():
    m = market(
        [(0, 99.99, 100.01)], [(10.5, -1, 99.97)], funding=[(5.0, 0.001), (100.3, 0.0002), (500.0, 0.01)]
    )
    r = replay(m, steady(1.0), fees=FREE)
    assert r.end_inventory == 1
    assert r.funding == pytest.approx(0.0002 * 1e4)  # flat at 5 s, and 500 s is after the end


def test_quotes_are_legal_and_never_cross():
    rng = np.random.default_rng(0)
    steps = np.cumsum(rng.integers(-3, 4, 1500)) * 0.001 + 70
    book = [(k * 0.27, round(p, 3), round(p + 0.001 * rng.integers(1, 5), 3)) for k, p in enumerate(steps)]
    m = market(
        book, [(k + 0.5, rng.choice([-1, 1]), 70 + rng.normal() * 0.05) for k in range(399)], unit=0.0025
    )
    r = replay(m, steady(0.1), fees=FREE, keep_orders=True)
    assert len(r.orders) > 500
    for time, side, price in r.orders:
        assert price == pytest.approx(legal_price(price, 2, -side), abs=1e-12)
        k = w.at(m.quotes.recv, time - w.ORDER_DELAY_US)  # the book we knew when sending it
        assert price > m.quotes.bid[k] if side < 0 else price < m.quotes.ask[k]


def test_cash_adds_up_and_inventory_stays_inside():
    rng = np.random.default_rng(1)
    mid = 100 + 0.01 * np.cumsum(rng.integers(-2, 3, 1600))
    book = [(k * 0.25, p - 0.01, p + 0.01) for k, p in enumerate(mid)]
    trades = [
        (k * 0.21 + 0.1, s, mid[int(k * 0.84)] + s * 0.03)
        for k in range(1900)
        if (s := rng.choice([-1, 1, 1]))
    ]
    m = market(book, trades, funding=[(200.0, 0.0003)])
    table = steady(0.6)
    table[..., 2] = -1.0  # hedge about a quarter of the time
    table[..., 3:] = -1.5
    r = replay(m, table, seed=3, fees=Fees(taker=4.5, maker=1.5, request=0.0))
    assert r.fills > 50 and r.hedges > 10 and r.most_held == 6
    parts = r.captured + r.carried - r.hedge_spread - r.taker_fees - r.funding
    assert r.profit == pytest.approx(parts, abs=1e-6)
    again = replay(m, table, seed=3, fees=Fees(taker=4.5, maker=1.5, request=0.0))
    assert again.profit == r.profit


def test_requests_are_counted():
    still = replay(market([(0, 99.99, 100.01)]), steady(1.0), fees=FREE)
    assert still.requests == 2  # two orders placed once, and never touched again
    moving = market([(0, 99.99, 100.01), (50, 100.00, 100.02), (60, 99.99, 100.01)])
    assert replay(moving, steady(1.0), fees=FREE).requests == 6


def test_requests_above_the_allowance_are_charged():
    from skew.referee import request_cost

    assert request_cost(requests=1000, dollars=2000.0, price=0.0005) == 0.0
    assert request_cost(requests=5000, dollars=2000.0, price=0.0005) == pytest.approx(1.5)


def test_bad_table_fails():
    table = steady(1.0)
    table[7, 3, 0] = math.nan
    with pytest.raises(ValueError):
        replay(market([(0, 99.99, 100.01)]), table)


def test_distance_between_grid_points_is_a_coin_flip():
    m = market(
        [(0, 99.99, 100.01)],
        [(k + 0.5, 1 if k % 2 else -1, 100.035 if k % 2 else 99.965) for k in range(399)],
    )
    prices = [round(f.price, 2) for f in replay(m, steady(1.25), fees=FREE, seed=5).log if f.side < 0]
    assert set(prices) == {100.02, 100.03}  # one spread, or one and a half
    assert 0.35 < np.mean(np.array(prices) == 100.02) < 0.65
