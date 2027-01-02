"""The real-market test: every maker through the referee on whole recorded days, judged by rules that
are fixed, and locked together with the code, before the days are opened.

    python -m skew.rehearsal lock            fix the rules and every file they depend on
    python -m skew.rehearsal play DAY...     replay the makers (SKEW_DELAY picks another delay)
    python -m skew.rehearsal judge DAY...    apply the rules

Cost is everything a maker pays, in basis points a fill: price moves against it, hedges, taker fees,
funding, requests beyond the free ones, and closing what it still holds when a window ends. Maker fees
are left out of the headline because they are the same for everyone. The lead with them, and the lead
without the closing cost, are reported beside it.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from skew import real_rules as rr
from skew.agent import load
from skew.data import DAY_US
from skew.locks import VERSIONS, hashes
from skew.real_agent import real_inputs, tables
from skew.referee import replay, request_cost
from skew.replay import outcomes
from skew.windows import SEC, SECONDS, _live_day, at, midnight, windows

LOCK, RESULT = Path("exams/real_rehearsal.json"), Path("exams/real_rehearsal_result.json")
OPENED = Path("exams/real_rehearsal_opened.json")  # when the days were first opened, and their data
OUT = Path("data/rehearsal")
LAST_OPEN = date(2026, 12, 28)  # later days are shut until the rules are locked
FIRST, DAYS, MOST_MISSING = date(2026, 12, 29), 2, 0.01
FILES = (
    "src/skew/*.py",
    "src/skew/*.c",
    "configs/*.json",
    "agents/lean/final_*.pt",
    "pyproject.toml",
    "uv.lock",
)
VOLUMES = tuple(np.linspace(28, 52, 13).tolist())  # fills a window
FILL_RULES = ("strict", "middle", "generous")
USUAL = 3  # the bonus shown against real makers: its volume is near the middle of VOLUMES
ENOUGH = 200  # fills a wallet needs to be ranked
KEPT = ("fills", "profit", "hedges", "requests", "dollars", "after", "maker_fees", "closing")
RULES = {
    "days": f"the first {DAYS} from {FIRST} with at most {MOST_MISSING:.0%} of Bitcoin's recording missing",
    "makers": "5 formulas and 5 seeds of the final bot, each at the same 6 bonuses",
    "formulas": "tuned apart for each of 6 ranges of spreads, on fit days only",
    "volumes": list(VOLUMES),
    "headline": "average cost per fill over these volumes, against the cheapest formula at each",
    "cost": "includes closing the last inventory, and leaves out the maker fee. Also shown the other ways",
    "go": "every seed cheaper, and the 95% interval by coin above 0",
    "fills": "strict",
    "shown but not judged": "other fill rules, other delays, real makers",
}


# --- the lock ---


def lock(root: Path = Path(".")) -> None:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    text = json.dumps(
        {"rules": RULES, "at": now, "versions": VERSIONS, "files": hashes(root, FILES)}, indent=1
    )
    (root / LOCK).parent.mkdir(exist_ok=True)
    with open(root / LOCK, "x") as f:
        f.write(text + "\n")


def chosen_days(root: Path = Path("."), first: date = FIRST, count: int = DAYS) -> list[date]:
    """The days the rules pick. A day with too much missing is replaced by the next one."""
    good, day = [], first
    while len(good) < count:
        if complete(day, root):
            good.append(day)
        day += timedelta(days=1)
    return good


def complete(day: date, root: Path = Path(".")) -> bool:
    """Whether little enough of a finished day is missing. Raises if the day is not over."""
    try:
        x = _live_day("BTC", day, root)
    except FileNotFoundError:  # nothing was recorded at all
        return False
    return x.usable and missing(x.gaps, day) <= MOST_MISSING * DAY_US


def missing(gaps: list[tuple[int, int]], day: date) -> int:
    """Microseconds of the day inside any gap. One outage can be listed twice, or began the day before."""
    total, covered, end = 0, midnight(day), midnight(day) + DAY_US
    for a, b in sorted(gaps):
        a, b = max(a, covered), min(b, end)
        if b > a:
            total, covered = total + b - a, b
    return total


def _data(days: list[date], root: Path) -> dict[str, str]:
    return hashes(root, [f"data/live/{d}/*" for d in days])


def open_days(days: list[date], root: Path = Path(".")) -> None:
    """Check, and put the first opening on record before anything is played."""
    check_open(days, root)
    if max(days) <= LAST_OPEN:
        return
    if (root / OPENED).exists():
        return check_open(days, root, opened=True)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    with open(root / OPENED, "x") as f:
        json.dump({"days": [str(d) for d in days], "at": now, "data": _data(days, root)}, f, indent=1)


def check_open(days: list[date], root: Path = Path("."), opened: bool = False) -> None:
    """Later days need the lock, nothing may have changed since, and only the days the rules pick will
    do. With `opened`, their data must also be what it was when they were first opened."""
    if max(days) <= LAST_OPEN:
        return
    if not (root / LOCK).exists():
        raise PermissionError("the rules are not locked yet")
    locked, now = json.loads((root / LOCK).read_text()), hashes(root, FILES)
    changed = [f for f in now | locked["files"] if now.get(f) != locked["files"].get(f)]
    if changed or locked["rules"] != RULES or locked["versions"] != VERSIONS:
        raise PermissionError(f"changed since the lock: {changed or 'rules or versions'}")
    if days != (chosen := chosen_days(root)):
        raise PermissionError(f"the rules pick {', '.join(map(str, chosen))}")
    if opened:
        if not (root / OPENED).exists():
            raise PermissionError("these days were never opened")
        then = json.loads((root / OPENED).read_text())
        if then["days"] != [str(d) for d in days] or then["data"] != _data(days, root):
            raise PermissionError("the data changed since these days were opened")


# --- playing ---


def bots() -> list[Path]:
    return sorted(Path("agents/lean").glob("final_*.pt"))


def after_a_minute(quote_ts, mids, ts, taker, px) -> np.ndarray:
    """What the maker of each trade had made 60 s later, in basis points. `taker` is +1 for a buy."""
    return -taker * (mids[at(quote_ts, ts + 60 * SEC)] - px) / px * 1e4


def in_windows(ts: np.ndarray, begins: np.ndarray) -> np.ndarray:
    """Which times fall in a window, the referee's way: after its beginning, up to its end."""
    k = np.searchsorted(begins, ts, side="left") - 1
    return (k >= 0) & (ts <= begins[np.maximum(k, 0)] + SECONDS * SEC)


def _real_makers(
    coin: str, day: date, starts: np.ndarray, delay: int, reason: str | None = None
) -> tuple[np.ndarray, list[str]]:
    """Every real fill inside the same windows, and the wallet that made it."""
    x = _live_day(coin, day, Path("."), reason)
    q, t = x.quotes, x.trades
    ts = t["ts"].to_numpy()
    inside = in_windows(ts, starts + delay)
    side, px = t["side"].to_numpy().astype(float), t["px"].to_numpy()
    mids = (q["bid_px"].to_numpy() + q["ask_px"].to_numpy()) / 2
    made = after_a_minute(q["ts"].to_numpy(), mids, ts[inside], side[inside], px[inside])
    return made, t["maker"].filter(inside).to_list()


@torch.no_grad()
def _play(job: tuple[str, date, tuple[str, ...], int, str | None]) -> dict | None:
    """One coin and day: {(fill rule, maker): [KEPT, bonus, window]}."""
    torch.set_num_threads(1)
    coin, day, fill_rules, step, reason = job
    news, order = rr.DELAYS[rr.SETTING]
    found = windows(coin, day, "live", 0, None, news, reason=reason)[::step]
    if not found:
        return None
    b, played = outcomes(found, order), {}
    formulas = json.loads(rr.BANDS.read_text())["formulas"]
    for name in [*formulas, *bots()]:
        rows = {rule: [] for rule in fill_rules}
        for k, bonus in enumerate(rr.BAND_BONUSES):
            if isinstance(name, Path):
                table = tables(load(name), real_inputs(b, torch.full((len(found),), bonus)))
            else:
                tuned = formulas[name][k]
                if tuned["bonus"] != bonus:
                    raise ValueError(f"{name} is not tuned for {bonus}")
                table = rr.banded_table(name, tuned, b)
            table = table.double().numpy()
            for rule in fill_rules:
                got = [replay(w, t, fills=rule, order_delay_us=order) for w, t in zip(found, table)]
                rows[rule].append(
                    [[sum(r.after[60]) if n == "after" else getattr(r, n) for r in got] for n in KEPT]
                )
        for rule in fill_rules:
            key = name.stem if isinstance(name, Path) else name
            played[rule, key] = np.array(rows[rule], float).transpose(1, 0, 2)
    starts = np.array([w.start for w in found])
    real = _real_makers(coin, day, starts, order, reason) if step == 1 and news is None else (np.zeros(0), [])
    return {
        "coin": coin,
        "day": str(day),
        "hour": (starts - midnight(day)) * 24 // DAY_US,
        "played": played,
    } | {"real": real}


def play(days: list[date], step: int = 1, workers: int = 8) -> None:
    open_days(days)
    if not bots():
        raise FileNotFoundError("no final bots")
    pairs = [(c, d) for d in days for c in rr.recorded_coins()]
    play_all(pairs, OUT / "_".join(map(str, days)), step, workers)


def play_all(
    pairs: list[tuple[str, date]], folder: Path, step: int = 1, workers: int = 8, reason: str | None = None
) -> None:
    """Every maker on every coin and day, at the delay this process was started with."""
    folder.mkdir(parents=True, exist_ok=True)
    rules = FILL_RULES if rr.SETTING in ("recorded", "0") else FILL_RULES[:1]
    if (folder / f"{rr.SETTING}_strict.npz").exists():
        raise FileExistsError(f"{folder} already has the {rr.SETTING} delay")
    jobs = [(c, d, rules, step, reason) for c, d in pairs]
    with ProcessPoolExecutor(workers) as pool:
        parts = [p for p in pool.map(_play, jobs) if p]
    size = [len(p["hour"]) for p in parts]
    label = {n: np.repeat([p[n] for p in parts], size) for n in ("coin", "day")}
    label["hour"] = np.concatenate([p["hour"] for p in parts])
    if any(len(p["real"][0]) for p in parts):  # wallets become numbers here and are never stored
        owners = np.unique([o for p in parts for o in p["real"][1]], return_inverse=True)[1]
        np.savez_compressed(
            folder / "real_makers.npz",
            made=np.concatenate([p["real"][0] for p in parts]),
            coin=np.repeat([p["coin"] for p in parts], [len(p["real"][0]) for p in parts]),
            owner=owners,
        )
    for rule in reversed(rules):  # strict last: it marks the delay as done
        makers = {
            m: np.concatenate([p["played"][rule, m] for p in parts], -1)
            for r, m in parts[0]["played"]
            if r == rule
        }
        flat = {f"{m}|{n}": x[k] for m, x in makers.items() for k, n in enumerate(KEPT)}
        np.savez_compressed(folder / f"{rr.SETTING}_{rule}.npz", **label, **flat)
    print(rr.SETTING, sum(size), "windows,", len(set(label["coin"])), "coins", flush=True)


# --- judging ---


class Scores:
    """Results summed by coin and by hour of each day, so that either can be redrawn."""

    def __init__(self, z):
        self.coin, self.day = np.asarray(z["coin"]), np.asarray(z["day"])
        self.coins, c = np.unique(self.coin, return_inverse=True)
        self.days, d = np.unique(self.day, return_inverse=True)
        self.shape = len(self.coins), 24 * len(self.days)
        cell = c * self.shape[1] + d * 24 + np.asarray(z["hour"])
        add = lambda x: np.bincount(cell, x, self.shape[0] * self.shape[1]).reshape(self.shape)
        self.windows = add(np.ones(len(cell)))
        names = dict.fromkeys(k.split("|")[0] for k in z if "|" in k)
        self.sums = {
            m: {n: np.stack([add(x) for x in np.asarray(z[f"{m}|{n}"])]) for n in KEPT if f"{m}|{n}" in z}
            for m in names
        }
        self.even = np.ones(self.shape)
        self.formulas = [n for n in rr.SPECS if n in self.sums]

    def total(self, maker: str, what: str, weight=None) -> np.ndarray:
        """One number for each bonus."""
        return (self.sums[maker][what] * (self.even if weight is None else weight)).sum((1, 2))

    def charge(self, maker: str, weight=None) -> np.ndarray:
        """Requests beyond the allowance, in basis points a fill. The allowance is shared by a whole test."""
        t = {n: self.total(maker, n, weight) for n in ("requests", "dollars", "fills", "hedges")}
        owed = np.array([request_cost(r, d) for r, d in zip(t["requests"], t["dollars"])])
        by_fills = t["dollars"] * t["fills"] / np.maximum(t["fills"] + t["hedges"], 1e-9)
        return owed / np.maximum(by_fills, 1e-9) * 1e4

    def cost(self, maker: str, weight=None, closing: float = 1, maker_fee: float = 0) -> np.ndarray:
        """Cost a fill at each of VOLUMES, on straight lines between bonuses. NaN where it never trades so much."""
        n = (self.windows * (self.even if weight is None else weight)).sum()
        fills = self.total(maker, "fills", weight) / n
        paid = self.charge(maker, weight) * fills - self.total(maker, "profit", weight) / n
        for what, share in (("closing", closing), ("maker_fees", maker_fee)):
            if share:
                paid = paid + share * self.total(maker, what, weight) / n
        order, x = np.argsort(fills), np.array(VOLUMES)
        return np.where(x > fills.max(), np.nan, np.interp(x, fills[order], paid[order]) / x)

    def score_by_coin(self, maker: str) -> np.ndarray:
        """Profit, less closing, plus the bonus for each fill, averaged over bonuses. Safer than a ratio
        for one coin."""
        t = self.sums[maker]
        gained = t["profit"] - t["closing"] + np.array(rr.BAND_BONUSES)[:, None, None] * t["fills"]
        return gained.mean(0).sum(1) / self.windows.sum(1)

    def lead(self, makers: list[str], weight=None, **how) -> float:
        """How much cheaper than the best formula, over the volumes both reach."""
        rules = np.stack([self.cost(n, weight, **how) for n in self.formulas])
        best = np.where(np.isnan(rules).all(0), np.nan, np.nanmin(np.nan_to_num(rules, nan=np.inf), 0))
        ours = np.mean([self.cost(m, weight, **how) for m in makers], 0)
        both = ~np.isnan(ours) & ~np.isnan(best)
        return float(1 - ours[both].mean() / best[both].mean()) if both.any() else float("nan")


def _interval(s: Scores, makers: list[str], draws: int, by_day: str | None) -> list[float]:
    """95% range when coins are redrawn, alone, with whole days, or with the hours of each day."""
    rng, (coins, hours), got = np.random.default_rng(0), s.shape, []
    many = lambda n: np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    for _ in range(draws):
        when = np.ones(hours)
        if by_day == "days":
            when = np.repeat(many(hours // 24), 24)
        elif by_day == "hours":
            when = many(hours)
        got.append(s.lead(makers, many(coins)[:, None] * when))
    return np.quantile(got, [0.025, 0.975]).tolist()


def verdict(s: Scores, makers: list[str], draws: int = 2000) -> dict:
    seeds = [s.lead([m]) for m in makers]
    by_coin = _interval(s, makers, draws, None)
    return {
        "lead": s.lead(makers),
        "lead_by_seed": seeds,
        "lead_without_closing": s.lead(makers, closing=False),
        "lead_with_maker_fee": s.lead(makers, maker_fee=True),
        "interval_by_coin": by_coin,
        "interval_by_coin_and_day": _interval(s, makers, draws, "days"),
        "interval_by_coin_and_hour": _interval(s, makers, draws, "hours"),
        "go": bool(min(seeds) > 0 and by_coin[0] > 0),
    }


def _against_real_makers(folder: Path, makers: list[str]) -> dict:
    """Average result 60 s after a fill. Coins are weighted by our own fills, so the mix is the same."""
    z = np.load(folder / "real_makers.npz")
    main, out = Scores(np.load(folder / "recorded_strict.npz")), {}
    ours = np.mean([main.sums[m]["fills"][USUAL].sum(1) for m in makers], 0)
    by_coin = np.array([z["made"][z["coin"] == c].mean() for c in main.coins])
    out["average real maker"] = float(by_coin @ ours / ours.sum())
    out["average real fill, no reweighting"] = float(z["made"].mean())
    count = np.bincount(z["owner"])
    wallets = (np.bincount(z["owner"], z["made"]) / np.maximum(count, 1))[count >= ENOUGH]
    out |= {"median wallet": float(np.median(wallets)), "wallets": len(wallets)}
    after = lambda s, m: s.total(m, "after")[USUAL] / s.total(m, "fills")[USUAL]
    versions = {
        "our bot": "recorded_strict",
        "our bot, no delay": "0_strict",
        "our bot, first in line": "recorded_generous",
        "our bot, both": "0_generous",
    }
    for name, file in versions.items():
        if (folder / f"{file}.npz").exists():
            s = Scores(np.load(folder / f"{file}.npz"))
            out[name] = float(np.mean([after(s, m) for m in makers]))
    out["share of wallets our bot beats"] = float((wallets < out["our bot"]).mean())
    return out


def judge(days: list[date]) -> dict:
    check_open(days, opened=True)
    out = summary(OUT / "_".join(map(str, days)), days)
    text = json.dumps(out, indent=1) + "\n"
    if max(days) > LAST_OPEN:
        with open(RESULT, "x") as f:  # scored once
            f.write(text)
    else:
        (OUT / "_".join(map(str, days)) / "result.json").write_text(text)
    return out


def summary(folder: Path, days: list[date]) -> dict:
    makers = [p.stem for p in bots()]
    s = Scores(np.load(folder / "recorded_strict.npz"))
    ours = np.mean([s.score_by_coin(m) for m in makers], 0)
    best = max((s.score_by_coin(n) for n in s.formulas), key=np.mean)
    out = {"days": list(map(str, days)), "windows": int(s.windows.sum()), "main": verdict(s, makers)}
    out["cost"] = {m: [round(x, 4) for x in s.cost(m).tolist()] for m in s.sums}
    out["fills"] = {m: (s.total(m, "fills") / s.windows.sum()).round(2).tolist() for m in s.sums}
    out["request_charge"] = {m: s.charge(m).round(4).tolist() for m in s.sums}
    out["by_day"] = {d: s.lead(makers, np.repeat(s.days == d, 24)[None] * s.even) for d in s.days.tolist()}
    out["score_over_best_formula_by_coin"] = dict(zip(s.coins.tolist(), (ours - best).round(3).tolist()))
    out["settings"] = {}
    for path in sorted(folder.glob("*_*.npz")):
        if path.stem != "real_makers":
            other = Scores(np.load(path))
            out["settings"][path.stem] = {"lead": other.lead(makers)} | {
                "by_seed": [other.lead([m]) for m in makers]
            }
    if (folder / "real_makers.npz").exists():
        out["real_makers"] = _against_real_makers(folder, makers)
    return out


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["lock"]:
            lock()
        case ["play", *days] if days:
            play([date.fromisoformat(d) for d in days])
        case ["judge", *days] if days:
            print(json.dumps(judge([date.fromisoformat(d) for d in days]), indent=1))
        case _:
            sys.exit(__doc__)
