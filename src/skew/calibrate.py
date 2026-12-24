"""Measure market settings for the simulator from real trades.

Everything is expressed in units where the typical spread is 1, so half a spread is 0.5.
Only training coins and days before July 2026 are read.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np

from skew.data import CONFIGS, Day, _config, load_day

DAYS = [date(2025, m, 1) for m in range(7, 13)] + [date(2026, m, 1) for m in range(1, 7)]
MIN_TRADES, MIN_DAYS, MAX_TRADES = 1500, 3, 60_000
EPISODE, EPISODES_A_DAY = 300, 40
LAG_US = 200_000  # how long our own quote takes to move


def coins() -> list[str]:
    return _config("coins")["train"]


def _merged(day: Day) -> tuple[np.ndarray, np.ndarray]:
    """One order often fills in several pieces at the same moment: count it once."""
    t = day.trades.group_by("ts", "side", maintain_order=True).agg().sort("ts", maintain_order=True)
    return t["ts"].to_numpy(), t["side"].to_numpy().astype(float)


def _book(day: Day) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(day.quotes[c].to_numpy() for c in ("ts", "bid_px", "ask_px"))


def coin_day(day: Day) -> dict | None:
    ts, side = _merged(day)
    if len(ts) < MIN_TRADES or len(day.quotes) < MIN_TRADES:
        return None
    ts, side = ts[:MAX_TRADES], side[:MAX_TRADES]
    qt, bid, ask = _book(day)
    before = np.maximum(np.searchsorted(qt, ts, side="left") - 1, 0)
    mid = (bid[before] + ask[before]) / 2
    half = ((ask[before] - bid[before]) / 2 / mid).mean()
    log_mid = np.log(mid)
    reach = lambda k: float((side[:-k] * (log_mid[k:] - log_mid[:-k])).mean() / half)
    alike = lambda k: float(np.corrcoef(side[k:], side[:-k])[0, 1]) if side.std() > 0 else 0.0
    return {
        "trades": len(ts),
        "reach_1": reach(1),
        "reach_20": reach(20),
        "alike_5": alike(5),
        "alike_20": alike(20),
        "move": float(np.sqrt((np.diff(log_mid) ** 2).mean()) / half),
    }


def market(rows: list[dict]) -> dict[str, float]:
    """Solve for the simulator's settings from the median day."""
    m = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    a5, a20 = np.clip(m["alike_5"], 0.01, 0.5), max(m["alike_20"], 0.002)
    persist = np.clip((min(a20, 0.95 * a5) / a5) ** (1 / 15), 0.85, 0.985)
    one_sided = np.clip(np.sqrt(a5 / persist**5), 0.1, 0.8)
    impact = np.clip(m["reach_1"] / 2, 0, 0.7)
    gap = max(m["reach_20"] - m["reach_1"], 0) / 2
    g = (persist - persist**20) / (1 - persist)
    drift = np.clip((gap - impact * one_sided**2 * g) / (one_sided * (g + 1)), 0, 0.2)
    vol = np.clip(m["move"] / 2, 0.2, 3)
    names = ("impact", "one_sided", "persist", "drift", "vol")
    return {k: round(float(x), 5) for k, x in zip(names, (impact, one_sided, persist, drift, vol))}


def pickoffs(day: Day) -> list[tuple[float, float]]:
    """Per 300-trade episode: how often, and how far, the book jumps past a quote 200 ms behind.

    Fitted as chance * exp(-distance / size) a side, per trade.
    """
    ts, _ = _merged(day)
    qt, bid, ask = _book(day)
    if len(ts) < MIN_TRADES or len(qt) < MIN_TRADES:
        return []
    mid = (bid + ask) / 2
    followed = mid[np.maximum(np.searchsorted(qt, qt - LAG_US, side="right") - 1, 0)]
    past_ask, past_bid = bid - followed, followed - ask  # book beyond where our quote is centred
    seen = np.searchsorted(qt, ts, side="right")  # first book update after each trade
    out = []
    for k in np.unique(np.linspace(0, len(ts) // EPISODE - 1, EPISODES_A_DAY).astype(int)):
        edge = seen[k * EPISODE : (k + 1) * EPISODE]
        recent = slice(max(edge[0] - 2000, 0), edge[0] + 1)
        spread = (ask[recent] - bid[recent]).mean()
        worst = np.full((2, EPISODE - 1), -np.inf)
        for i, (a, b) in enumerate(zip(edge[:-1], edge[1:])):
            if b > a:
                worst[:, i] = past_ask[a:b].max(), past_bid[a:b].max()
        near, far = (worst >= 0.5 * spread).mean(), (worst >= 1.5 * spread).mean()
        size = float(np.clip(1 / np.log(near / far), 0.15, 3)) if near > far > 0 else 3.0 if far else 0.35
        chance = float(np.clip(near * np.exp(0.5 / size), 0, 0.45))
        out.append((round(chance, 5), round(size, 4)))
    return out


def measure(coin: str) -> dict | None:
    rows, jumps = [], []
    for when in DAYS:
        try:
            day = load_day(coin, when, "tardis")
        except FileNotFoundError:
            continue
        if day.usable and (row := coin_day(day)):
            rows.append(row)
            jumps += pickoffs(day)
    return market(rows) | {"pickoffs": jumps} if len(rows) >= MIN_DAYS else None


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        found = dict(zip(coins(), pool.map(measure, coins())))
    kept = {c: m for c, m in found.items() if m}
    (CONFIGS / "markets_train.json").write_text(json.dumps(kept, separators=(",", ":")) + "\n")
    print(len(kept), "coins kept; too thin:", sorted(set(found) - set(kept)))
    for name in ("impact", "one_sided", "persist", "drift", "vol"):
        print(f"{name:10}", np.quantile([m[name] for m in kept.values()], [0.05, 0.5, 0.95]).round(3))
    jumps = np.array([j for m in kept.values() for j in m["pickoffs"]])
    print(
        "pick-offs ",
        len(jumps),
        "chance, size",
        np.quantile(jumps, [0.1, 0.5, 0.9], axis=0).round(3).tolist(),
    )
