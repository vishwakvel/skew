"""Market data: legal prices, the held-out lock, loading and cleaning.

All times are integer microseconds, UTC. `ts` is when the exchange stamped an event and
`recv` is when it reached us; anything making decisions may only use `recv`.
"""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Literal

import polars as pl

from skew.record import read_lines

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
FIRST_RECORDED_DAY = date(2026, 12, 24)
REPLAY_US = 5_000_000  # on connect the server resends old trades; nothing live is this late
HARMLESS = {"repeat", "replayed"}  # caused by reconnecting, no data is lost

QUOTES = {"ts": pl.Int64, "recv": pl.Int64}
QUOTES |= dict.fromkeys(("bid_px", "bid_sz", "ask_px", "ask_sz"), pl.Float64)
TRADES = {"ts": pl.Int64, "recv": pl.Int64, "side": pl.Int8, "px": pl.Float64, "sz": pl.Float64}
TRADES |= dict.fromkeys(("tid", "maker", "taker"), pl.String)


@cache
def _config(name: str) -> dict:
    return json.loads((CONFIGS / f"{name}.json").read_text())


# --- legal prices ---


def sz_decimals(coin: str) -> int:
    return _config("meta")["szDecimals"][coin]


def tick_size(px: float, sz_decimals: int) -> float:
    """At most 5 significant figures and 6 - sz_decimals decimals; whole numbers always pass."""
    if not (px > 0 and math.isfinite(px)):
        raise ValueError(f"bad price {px}")
    return min(1.0, 10.0 ** max(math.floor(math.log10(px)) - 4, sz_decimals - 6))


def legal_price(px: float, sz_decimals: int, side: int) -> float:
    """Round away from the mid: up for an ask (side=+1), down for a bid (side=-1)."""
    tick = tick_size(px, sz_decimals)
    n = px / tick
    n = math.ceil(n - 1e-9 * n) if side > 0 else math.floor(n + 1e-9 * n)
    if n <= 0:
        raise ValueError(f"{px} is below the smallest legal price")
    return round(n * tick, -round(math.log10(tick)))


# --- held-out lock ---


def check_access(coin: str, day: date, reason: str | None = None, root: Path = Path(".")) -> None:
    """Refuse held-out coins unless a reason is given, and log every read."""
    coins = _config("coins")
    if coin == "BTC" or coin in coins["train"]:
        return
    if coin not in coins["held_out"]:
        raise KeyError(coin)
    if not reason:
        raise PermissionError(f"{coin} is held out: give a reason to read it")
    if day >= FIRST_RECORDED_DAY and not (root / "exams/freeze.json").exists():
        raise PermissionError(f"{coin} on {day} is final-test data and nothing is frozen yet")
    (root / "exams").mkdir(exist_ok=True)
    row = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "coin": coin}
    with open(root / "exams/opened.jsonl", "a") as f:
        f.write(json.dumps(row | {"day": day.isoformat(), "reason": reason}) + "\n")


# --- cleaning ---


def _drop(df: pl.DataFrame, rules: list[tuple[str, pl.Expr]]) -> tuple[pl.DataFrame, dict]:
    """Apply rules in turn. A row counts under the first rule it breaks."""
    df, dropped = df.sort("recv", maintain_order=True), {}
    for name, bad in rules:
        kept = df.filter(~bad)
        dropped[name] = len(df) - len(kept)
        df = kept
    return df, dropped


def _empty(*cols: str) -> pl.Expr:
    return pl.any_horizontal(~(pl.col(c).fill_null(0).fill_nan(0) > 0) for c in cols)


_OUT_OF_ORDER = ("out_of_order", pl.col("ts") < pl.col("ts").cum_max())


def clean_quotes(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    empty = _empty("bid_px", "bid_sz", "ask_px", "ask_sz")
    crossed = pl.col("bid_px") >= pl.col("ask_px")
    return _drop(df, [("empty", empty), ("crossed", crossed), _OUT_OF_ORDER])


def clean_trades(df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
    replayed = pl.col("recv") - pl.col("ts") > REPLAY_US
    repeat = ~pl.col("tid").is_first_distinct()
    rules = [("empty", _empty("px", "sz")), ("replayed", replayed), ("repeat", repeat)]
    return _drop(df, [*rules, _OUT_OF_ORDER])


def is_usable(rows: int, dropped: dict[str, int]) -> bool:
    """False once more than 1% of the rows were really lost, or if there were none."""
    lost = sum(n for name, n in dropped.items() if name not in HARMLESS)
    return rows > 0 and lost <= 0.01 * rows


# --- loading ---


@dataclass(frozen=True)
class Day:
    quotes: pl.DataFrame
    trades: pl.DataFrame
    dropped: dict[str, dict[str, int]]
    usable: bool


def parse_live(lines: Iterable[str], coin: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Turn recorded lines into tables. Any change in the message format raises."""
    quotes, trades, tag = [], [], f'"coin":"{coin}"'
    for line in lines:
        if tag not in line:
            continue
        recv, raw = line.split(" ", 1)
        recv, msg = int(recv) // 1000, json.loads(raw)
        if msg["channel"] == "bbo":
            d = msg["data"]
            sides = [(float(s["px"]), float(s["sz"])) if s else (None, None) for s in d["bbo"]]
            bid, ask = sides
            quotes.append((d["time"] * 1000, recv, *bid, *ask))
        elif msg["channel"] == "trades":
            for t in msg["data"]:
                buyer, seller = t["users"]
                side = {"B": 1, "A": -1}[t["side"]]
                people = (seller, buyer) if side > 0 else (buyer, seller)
                row = (t["time"] * 1000, recv, side, float(t["px"]), float(t["sz"]))
                trades.append((*row, str(t["tid"]), *people))
    return (
        pl.DataFrame(quotes, schema=QUOTES, orient="row"),
        pl.DataFrame(trades, schema=TRADES, orient="row"),
    )


def _tardis(coin: str, day: date, root: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    base, name = root / "data/tardis/hyperliquid", f"{day:%Y/%m/%d}/{coin}.csv.gz"
    times = {"timestamp": "ts", "local_timestamp": "recv"}
    btc = coin == "BTC"  # kept as a price signal only, so quotes without trades
    path = root / f"data/btc/{day:%Y_%m}.csv.gz" if btc else base / "quotes" / name
    names = {"bid_price": "bid_px", "bid_amount": "bid_sz", "ask_price": "ask_px", "ask_amount": "ask_sz"}
    quotes = pl.read_csv(path, infer_schema=False).rename(times | names)
    quotes = quotes.select(pl.col(c).cast(t) for c, t in QUOTES.items())
    if btc:
        return quotes, pl.DataFrame(schema=TRADES)
    trades = pl.read_csv(base / "trades" / name, infer_schema=False)
    trades = trades.rename(times | {"price": "px", "amount": "sz", "id": "tid"}).with_columns(
        pl.col("side").replace_strict({"buy": 1, "sell": -1}, return_dtype=pl.Int8),
        maker=pl.lit(None, pl.String),
        taker=pl.lit(None, pl.String),
    )
    return quotes, trades.select(pl.col(c).cast(t) for c, t in TRADES.items())


def load_day(
    coin: str,
    day: date,
    source: Literal["tardis", "live"],
    reason: str | None = None,
    root: Path = Path("."),
) -> Day:
    check_access(coin, day, reason, root)
    if source == "tardis":
        raw_quotes, raw_trades = _tardis(coin, day, root)
    else:
        folder = root / f"data/live/{day}"
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        # ponytail: rereads the whole day for each coin; split by coin if training needs it faster
        raw_quotes, raw_trades = parse_live(read_lines(folder), coin)
    quotes, dq = clean_quotes(raw_quotes)
    trades, dt = clean_trades(raw_trades)
    usable = is_usable(len(raw_quotes), dq) and (
        is_usable(len(raw_trades), dt) or (coin == "BTC" and source == "tardis")
    )
    return Day(quotes, trades, {"quotes": dq, "trades": dt}, usable)
