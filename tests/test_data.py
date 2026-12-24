import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from skew.data import (
    check_access,
    clean_quotes,
    clean_trades,
    is_usable,
    legal_price,
    parse_live,
    sz_decimals,
)

# --- legal prices ---


@pytest.mark.parametrize(
    "px,szd,side,want",
    [
        (107141.3, 5, +1, 107142.0),  # whole numbers are legal past 5 figures
        (107141.3, 5, -1, 107141.0),
        (1234.56, 1, +1, 1234.6),  # 5 significant figures binds
        (0.0123456, 0, -1, 0.012345),  # 5 figures and 6 decimals agree
        (0.0123456, 2, +1, 0.0124),  # 6 - 2 = 4 decimals binds
        (9.99996, 0, +1, 10.0),  # crosses a power of ten
        (1234.6, 1, +1, 1234.6),  # already legal: unchanged
        (1234.6, 1, -1, 1234.6),
    ],
)
def test_legal_price(px, szd, side, want):
    assert legal_price(px, szd, side) == pytest.approx(want, abs=1e-12)


def test_random_prices_are_legal_and_round_away():
    rng = np.random.default_rng(0)
    for px, szd in zip(10 ** rng.uniform(0, 5.3, 5000), rng.integers(0, 6, 5000)):
        for side in (1, -1):
            p = legal_price(px, int(szd), side)
            assert (p - px) * side >= -1e-9 * px
            d = Decimal(repr(p)).normalize()
            assert d == d.to_integral() or (
                len(d.as_tuple().digits) <= 5 and -d.as_tuple().exponent <= 6 - szd
            )


@pytest.mark.parametrize("px", [0.00001, 0.0, -1.0, float("nan")])
def test_impossible_prices_fail(px):
    with pytest.raises(ValueError):
        legal_price(px, 2, -1)


def test_unknown_coin_fails():
    assert sz_decimals("BTC") == 5
    with pytest.raises(KeyError):
        sz_decimals("NOPE")


# --- held-out coins ---


def test_lists_are_disjoint():
    c = json.loads(Path("configs/coins.json").read_text())
    assert len(set(c["train"])) == 68 and len(set(c["held_out"])) == 34
    assert not set(c["train"]) & set(c["held_out"])


def test_held_out_needs_a_reason_and_is_logged(tmp_path):
    with pytest.raises(PermissionError):
        check_access("SOL", date(2026, 9, 1), root=tmp_path)
    check_access("SOL", date(2026, 9, 1), "calibration table", root=tmp_path)
    row = json.loads((tmp_path / "exams/opened.jsonl").read_text())
    assert (row["coin"], row["day"], row["reason"]) == ("SOL", "2026-09-01", "calibration table")


def test_recorded_held_out_days_stay_shut_until_the_freeze(tmp_path):
    for day in (date(2026, 12, 24), date(2026, 12, 25)):
        with pytest.raises(PermissionError):
            check_access("SOL", day, "just looking", root=tmp_path)
    (tmp_path / "exams").mkdir(exist_ok=True)
    (tmp_path / "exams/freeze.json").write_text("{}")
    check_access("SOL", date(2026, 12, 25), "final test", root=tmp_path)


def test_training_coins_and_btc_are_open(tmp_path):
    check_access("ADA", date(2026, 12, 25), root=tmp_path)
    check_access("BTC", date(2026, 12, 25), root=tmp_path)


def test_unknown_coin_is_refused(tmp_path):
    with pytest.raises(KeyError):
        check_access("NOPE", date(2026, 9, 1), root=tmp_path)


# --- cleaning ---


def quotes(*rows):
    cols = ["ts", "recv", "bid_px", "bid_sz", "ask_px", "ask_sz"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def trades(*rows):
    full = [(ts, recv, 1, 1.0, 1.0, tid, None, None) for ts, recv, tid in rows]
    schema = {"ts": pl.Int64, "recv": pl.Int64, "side": pl.Int8, "px": pl.Float64, "sz": pl.Float64}
    schema |= {"tid": pl.String, "maker": pl.String, "taker": pl.String}
    return pl.DataFrame(full, schema=schema, orient="row")


def test_quotes_drop_and_count():
    df, dropped = clean_quotes(
        quotes(
            (10, 11, 1.0, 1.0, 2.0, 1.0),
            (20, 21, 2.0, 1.0, 2.0, 1.0),  # crossed
            (30, 31, None, None, 2.0, 1.0),  # one side missing
            (5, 41, 1.0, 1.0, 2.0, 1.0),  # older than one already seen
            (50, 51, 1.0, 1.0, 2.0, 1.0),
        )
    )
    assert df["ts"].to_list() == [10, 50]
    assert dropped == {"crossed": 1, "empty": 1, "out_of_order": 1}


def test_quotes_are_ordered_by_arrival():
    df, _ = clean_quotes(quotes((20, 25, 1.0, 1.0, 2.0, 1.0), (10, 15, 1.0, 1.0, 2.0, 1.0)))
    assert df["recv"].to_list() == [15, 25]


def test_trades_drop_repeats():
    df, dropped = clean_trades(trades((10, 11, "a"), (10, 12, "a"), (13, 14, "b")))
    assert df["tid"].to_list() == ["a", "b"] and dropped["repeat"] == 1


def test_replayed_trades_are_not_live():
    df, dropped = clean_trades(trades((0, 5_000_001, "old"), (5_000_000, 5_100_000, "new")))
    assert df["tid"].to_list() == ["new"] and dropped["replayed"] == 1


@pytest.mark.parametrize(
    "dropped,want",
    [({"crossed": 1}, True), ({"crossed": 3}, False), ({"replayed": 50, "repeat": 50}, True)],
)
def test_usable(dropped, want):
    assert is_usable(200, dropped) is want


def test_an_empty_day_is_not_usable():
    assert is_usable(0, {}) is False


# --- recorded messages ---

TRADE = (
    '1798134879500000000 {"channel":"trades","data":[{"coin":"ADA","side":"A","px":"0.5",'
    '"sz":"10","time":1798134879353,"hash":"0x0","tid":7,"users":["0xbuyer","0xseller"]}]}'
)
QUOTE = (
    '1798134883700000000 {"channel":"bbo","data":{"coin":"ADA","time":1798134883360,'
    '"bbo":[{"px":"0.49","sz":"3","n":1},{"px":"0.51","sz":"4","n":2}]}}'
)


def test_parse_live():
    q, t = parse_live([TRADE, QUOTE, TRADE.replace("ADA", "BTC")], "ADA")
    r = t.row(0, named=True)
    assert len(t) == 1
    assert (r["ts"], r["recv"], r["side"]) == (1798134879353000, 1798134879500000, -1)
    assert (r["maker"], r["taker"]) == ("0xbuyer", "0xseller")  # a sell hits the resting buyer
    assert q.row(0) == (1798134883360000, 1798134883700000, 0.49, 3.0, 0.51, 4.0)


def test_parse_live_buy():
    _, t = parse_live([TRADE.replace('"side":"A"', '"side":"B"')], "ADA")
    r = t.row(0, named=True)
    assert (r["side"], r["maker"], r["taker"]) == (1, "0xseller", "0xbuyer")


def test_parse_live_empty_side_counts_as_empty():
    q, _ = parse_live([QUOTE.replace('{"px":"0.49","sz":"3","n":1}', "null")], "ADA")
    assert clean_quotes(q)[1]["empty"] == 1


@pytest.mark.parametrize(
    "raw",
    ['{"channel":"bbo","data":{"coin":"ADA","time":1}}', '{"channel":"bbo","data":{"coin":"ADA","time":1,"bbo":[null]}}'],
)
def test_parse_live_stops_on_a_changed_format(raw):
    with pytest.raises((KeyError, ValueError)):
        parse_live([f"1 {raw}"], "ADA")
