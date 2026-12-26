import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from skew.data import (
    _parse_live,
    check_access,
    clean_quotes,
    clean_trades,
    is_usable,
    legal_price,
    load_day,
    silences,
    sz_decimals,
)
from skew.record import HourlyWriter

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
        (97144.00007, 5, +1, 97145.0),  # a hair above legal still rounds up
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
    full = [(ts, recv, 1, 1.0, 1.0, tid, None, None, False) for ts, recv, tid in rows]
    schema = {"ts": pl.Int64, "recv": pl.Int64, "side": pl.Int8, "px": pl.Float64, "sz": pl.Float64}
    schema |= {"tid": pl.String, "maker": pl.String, "taker": pl.String, "replay": pl.Boolean}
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


def test_late_live_trades_are_kept():
    df, dropped = clean_trades(trades((0, 7_000_000, "late"), (8_000_000, 8_100_000, "new")))
    assert df["tid"].to_list() == ["late", "new"] and sum(dropped.values()) == 0


def test_trades_out_of_order_are_dropped():
    df, dropped = clean_trades(trades((20, 21, "a"), (10, 22, "b")))
    assert df["tid"].to_list() == ["a"] and dropped["out_of_order"] == 1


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
    q, t = _parse_live([TRADE, QUOTE, TRADE.replace("ADA", "BTC")], "ADA")
    r = t.row(0, named=True)
    assert len(t) == 1
    assert (r["ts"], r["recv"], r["side"]) == (1798134879353000, 1798134879500000, -1)
    assert (r["maker"], r["taker"]) == ("0xbuyer", "0xseller")  # a sell hits the resting buyer
    assert q.row(0) == (1798134883360000, 1798134883700000, 0.49, 3.0, 0.51, 4.0)


def test_parse_live_buy():
    _, t = _parse_live([TRADE.replace('"side":"A"', '"side":"B"')], "ADA")
    r = t.row(0, named=True)
    assert (r["side"], r["maker"], r["taker"]) == (1, "0xseller", "0xbuyer")


def test_parse_live_empty_side_counts_as_empty():
    q, _ = _parse_live([QUOTE.replace('{"px":"0.49","sz":"3","n":1}', "null")], "ADA")
    assert clean_quotes(q)[1]["empty"] == 1


@pytest.mark.parametrize(
    "raw",
    [
        '{"channel":"bbo","data":{"coin":"ADA","time":1}}',
        '{"channel":"bbo","data":{"coin":"ADA","time":1,"bbo":[null]}}',
    ],
)
def test_parse_live_stops_on_a_changed_format(raw):
    with pytest.raises((KeyError, ValueError)):
        _parse_live([f"1 {raw}"], "ADA")


def test_first_trades_after_a_connection_are_replays():
    """On subscribe the server resends about 30 old trades, some only a second old."""
    connected = '1798134879000000000 {"channel":"connected"}'
    second = TRADE.replace('"tid":7', '"tid":8')
    _, t = _parse_live([connected, TRADE, second, connected, TRADE.replace('"tid":7', '"tid":9')], "ADA")
    assert t["replay"].to_list() == [True, False, True]
    df, dropped = clean_trades(t)
    assert df["tid"].to_list() == ["8"] and dropped["replayed"] == 2
    assert "replay" not in df.columns


# --- loading a recorded day ---

NOON = 1798113600_000000000  # 2026-12-24 12:00 UTC


def record_day(root, coin="ADA", seconds=(0, 1, 2)):
    w = HourlyWriter(root / "data/live")
    w.write(NOON, '{"channel":"connected"}')
    for k in seconds:
        at = NOON + k * 1_000_000_000
        for line in (QUOTE, TRADE, TRADE):
            raw = line.split(" ", 1)[1].replace("ADA", coin)
            ms = str(at // 1_000_000 - 300)
            raw = raw.replace("1798134883360", ms).replace("1798134879353", ms)
            w.write(at, raw.replace('"tid":7', f'"tid":{at}'))
    w.close()


def test_load_live_day_reports_what_is_missing(tmp_path):
    record_day(tmp_path, seconds=(0, 1, 2, 60))
    d = load_day("ADA", date(2026, 12, 24), "live", root=tmp_path)
    us = NOON // 1000
    midnight = us - 12 * 3_600_000_000
    assert d.usable and len(d.quotes) == 4
    assert d.gaps == [
        (midnight, us),
        (us + 2_000_000, us + 60_000_000),
        (us + 60_000_000, midnight + 86_400_000_000),
    ]


def test_logged_gaps_reach_the_loader(tmp_path):
    record_day(tmp_path)
    us = NOON // 1000
    rows = [
        {"start": us + 1, "end": us + 9, "why": "disconnect"},
        {"start": us + 2, "end": us + 5, "why": "trades refused", "coin": "BTC"},
    ]
    (tmp_path / "data/live/gaps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    d = load_day("ADA", date(2026, 12, 24), "live", root=tmp_path)
    assert (us + 1, us + 9) in d.gaps and (us + 2, us + 5) not in d.gaps


def test_load_day_refuses_held_out_coins(tmp_path):
    record_day(tmp_path, "SOL")
    for reason in (None, " ", "curious"):
        with pytest.raises(PermissionError):
            load_day("SOL", date(2026, 12, 24), "live", reason, root=tmp_path)


def test_mistyped_source_is_refused(tmp_path):
    record_day(tmp_path)
    with pytest.raises(ValueError):
        load_day("ADA", date(2026, 12, 24), "Live", root=tmp_path)


def test_day_without_trades_is_not_usable(tmp_path):
    w = HourlyWriter(tmp_path / "data/live")
    w.write(NOON, QUOTE.split(" ", 1)[1])
    w.close()
    assert not load_day("ADA", date(2026, 12, 24), "live", root=tmp_path).usable


def test_silence_in_bitcoin_is_a_hole_in_the_download():
    ts = [t * 1_000_000 for t in (0, 5, 30, 31, 100, 101)]
    assert silences(pl.DataFrame({"ts": ts}), 30_000_000) == [(31_000_000, 100_000_000)]


@pytest.mark.skipif(not Path("data/btc/2026_03.csv.gz").exists(), reason="needs the downloaded history")
def test_known_hole_is_reported():
    (hole,) = load_day("BTC", date(2026, 3, 1), "tardis").gaps
    begin = datetime(2026, 3, 1, 7, 6, 2, tzinfo=UTC).timestamp()
    assert hole[0] / 1e6 == pytest.approx(begin, abs=1.5)
    assert (hole[1] - hole[0]) / 1e6 == pytest.approx(153.8, abs=1)
