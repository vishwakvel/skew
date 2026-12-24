"""Measure market settings for the simulator from real trades.

Everything is expressed in units where the typical spread is 1, so half a spread is 0.5.
Only days before July 2026 are read, and held-out coins only for the exam, with a reason.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np

from skew.data import CONFIGS, Day, _config, load_day

DAYS = [date(2025, m, 1) for m in range(7, 13)] + [date(2026, m, 1) for m in range(1, 7)]
MIN_TRADES, MIN_DAYS, MAX_TRADES = 1500, 3, 60_000
EPISODE, EPISODES_A_DAY = 300, 40
LAG_US = 200_000  # how long our own quote takes to move
MARK_US = 1_000_000  # a pick-off is costed at the mid this long after the book reaches our quote
STEP = 0.6  # trades per simulated step: customers do not come, or do not trade, every step
MOST = 0.45  # largest chance of a jump, per side and step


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
    """Solve for the simulator's settings from the median day.

    With trade signs that lean `one_sided` toward a wave, and waves surviving each trade with chance
    `rho`, the price follows a trade by `impact + drift * one_sided` after 1 trade, and signs k trades
    apart agree by `one_sided**2 * rho**k`. Drift is usually negative: flow that can be predicted
    moves the price less. Everything is then turned from "per trade" into "per simulated step".
    """
    m = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    a5, a20 = np.clip(m["alike_5"], 0.01, 0.5), max(m["alike_20"], 0.002)
    rho = np.clip((min(a20, 0.95 * a5) / a5) ** (1 / 15), 0.85, 0.985)
    one_sided = np.clip(np.sqrt(a5 / rho**5), 0.1, 0.8)
    first, later = m["reach_1"] / 2, (m["reach_20"] - m["reach_1"]) / 2
    g = (rho - rho**20) / (1 - rho)
    drift = np.clip((later / g - first * one_sided**2) / (one_sided * (1 - one_sided**2)), -0.3, 0.3)
    impact = np.clip(first - drift * one_sided, 0, 0.8)
    known = impact**2 + drift**2 + 2 * impact * drift * one_sided
    vol = np.clip(np.sqrt(max((m["move"] / 2) ** 2 - known, 0)), 0.2, 3)
    out = {"impact": impact, "one_sided": one_sided, "persist": rho**STEP}
    out |= {"drift": drift * STEP, "vol": vol * STEP**0.5}
    return {k: round(float(x), 5) for k, x in out.items()}


def pickoffs(day: Day) -> tuple[list[tuple[float, float, float]], list[float]]:
    """How often, and how far, the best opposite price jumps past a quote 200 ms behind.

    Each 300-trade stretch is fitted, per side and step, as
    `chance * exp(-max(distance - start, 0) / size)`. `start` is above 0 only where jumps are so common
    that `chance` reaches its limit. Also returns what each jump cost a quote half a spread out.
    """
    ts, _ = _merged(day)
    qt, bid, ask = _book(day)
    if len(ts) < MIN_TRADES or len(qt) < MIN_TRADES:
        return [], []
    mid = (bid + ask) / 2
    followed = mid[np.maximum(np.searchsorted(qt, qt - LAG_US, side="right") - 1, 0)]
    past = np.stack([bid - followed, followed - ask])  # opposite price beyond where we are centred
    marked = mid[np.searchsorted(qt, qt + MARK_US, side="right") - 1] - followed
    seen = np.searchsorted(qt, ts, side="right")  # first book update after each trade
    out, losses = [], []
    for k in np.unique(np.linspace(0, len(ts) // EPISODE - 1, EPISODES_A_DAY).astype(int)):
        edge = seen[k * EPISODE : (k + 1) * EPISODE]
        recent = slice(max(edge[0] - 2000, 0), edge[0] + 1)
        spread = (ask[recent] - bid[recent]).mean()
        worst = np.full((2, EPISODE - 1), -np.inf)
        for i, (a, b) in enumerate(zip(edge[:-1], edge[1:])):
            if b > a:
                worst[:, i] = past[:, a:b].max(1)
                for side, up in enumerate((1, -1)):
                    if worst[side, i] >= 0.5 * spread:
                        touch = a + np.argmax(past[side, a:b] >= 0.5 * spread)
                        losses.append(float(up * marked[touch] / spread - 0.5))
        near, far = ((worst >= x * spread).mean() for x in (0.5, 1.5))
        size = float(np.clip(1 / np.log(near / far), 0.15, 3)) if near > far > 0 else 3.0 if far else 0.35
        chance = STEP * near * np.exp(0.5 / size)
        start = size * np.log(chance / MOST) if chance > MOST else 0.0
        out.append((round(float(min(chance, MOST)), 5), round(float(start), 4), round(size, 4)))
    return out, losses


def _push(fits: list[tuple[float, float, float]], losses: list[float]) -> float:
    """How much further the mid is than the opposite price that reached us: half a spread or more."""
    if len(losses) < 20:
        return 0.5
    chance, start, size = np.array(fits).T
    beyond = np.maximum(start - 0.5, 0)
    rate = chance * np.exp(-np.maximum(0.5 - start, 0) / size)
    return round(float(np.clip(np.mean(losses) - np.average(beyond + size, weights=rate), 0, 3)), 4)


def measure(coin: str, reason: str | None = None) -> dict | None:
    rows, jumps, losses = [], [], []
    for when in DAYS:
        try:
            day = load_day(coin, when, "tardis", reason)
        except FileNotFoundError:
            continue
        if day.usable and (row := coin_day(day)):
            rows.append(row)
            fits, costs = pickoffs(day)
            jumps, losses = jumps + fits, losses + costs
    if len(rows) < MIN_DAYS:
        return None
    return market(rows) | {"push": _push(jumps, losses), "pickoffs": jumps}


if __name__ == "__main__":  # python -m skew.calibrate [reason for opening the held-out coins]
    reason = sys.argv[1] if len(sys.argv) > 1 else None
    names = _config("coins")["held_out"] if reason else coins()
    with ProcessPoolExecutor(5) as pool:
        found = dict(zip(names, pool.map(measure, names, [reason] * len(names))))
    kept = {c: m for c, m in found.items() if m}
    out = CONFIGS / ("markets_heldout.json" if reason else "markets_train.json")
    out.write_text(json.dumps(kept, separators=(",", ":")) + "\n")
    print(len(kept), "coins kept; too thin:", sorted(set(found) - set(kept)))
    for name in ("impact", "one_sided", "persist", "drift", "vol", "push"):
        print(f"{name:10}", np.quantile([m[name] for m in kept.values()], [0.05, 0.5, 0.95]).round(3))
    jumps = np.array([j for m in kept.values() for j in m["pickoffs"]])
    print(
        "pick-offs ",
        len(jumps),
        "chance, start, size",
        np.quantile(jumps, [0.1, 0.5, 0.9], axis=0).round(3).tolist(),
    )
