"""The final test: new days, on coins that nobody has touched. Fixed beforehand, scored once.

    python -m skew.final lock DAY    fix the rules, coins and files; DAY is the first day, not yet begun
    python -m skew.final status      is everything still as locked, and which days count so far
    python -m skew.final play        after the last day: open it and replay the makers (SKEW_DELAY as usual)
    python -m skew.final judge       apply the rules
    python -m skew.final dry         the same path on 28 December and training coins

The held-out recordings are refused by `check_access` until `play` opens them, because only that
writes `exams/freeze.json`.
"""

import copy
import json
import re
import sys
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from skew import real_rules as rr
from skew import rehearsal
from skew.data import FIRST_RECORDED_DAY, _config
from skew.locks import VERSIONS, hashes
from skew.record import read_lines
from skew.rehearsal import VOLUMES, Scores, _interval, chosen_days, complete, play_all, summary
from skew.windows import fetch_funding, funding_rates, midnight

LOCK, OPENED = Path("exams/final.json"), Path("exams/final_opened.json")
RESULT, FREEZE = Path("exams/final_result.json"), Path("exams/freeze.json")
OUT, DRY = Path("data/final"), Path("data/final_dry")
REASON = "Final test, opened after its last day"
DAYS, FEWEST_COINS = 14, 15
FEWEST_TRADES, SLOWEST_BOOK = 3000, 5.0  # trades a day, and median seconds between book updates
CLOSE = -0.05
MAKER_FEES = {"0.8": 0.8 / 1.5, "1.5": 1.0}  # basis points, as shares of the usual fee
MODULES = (
    *("agent", "baselines", "data", "final", "locks", "real_agent", "real_rules", "record", "referee"),
    *("rehearsal", "replay", "rivals", "sim", "views", "windows", "__init__"),
)
FILES = (
    *(f"src/skew/{m}.py" for m in MODULES),
    "src/skew/sweep.c",
    "configs/*.json",
    "agents/lean/final_*.pt",
    "pyproject.toml",
    "uv.lock",
)
RULES = {
    "coins": f"held-out, at least {FEWEST_TRADES} trades a day and a book update every {SLOWEST_BOOK:g} s "
    "(median), counted before the lock",
    "days": f"the first {DAYS} full UTC days with at most 1% of Bitcoin's recording missing",
    "makers": "5 formulas and 5 seeds of the final bot, each at the same 6 bonuses",
    "volumes": list(VOLUMES),
    "headline": "average cost per fill over these volumes, against the cheapest formula at each. Includes "
    "closing the last inventory and leaves out the maker fee",
    "range": "95%, redrawing coins and days together",
    "Wins": "every seed cheaper, and the whole range above 0",
    "Matches": f"not a win, but the whole range above {CLOSE:.0%}",
    "Behind": "anything else",
    "also shown": "the design's first mark: 10% cheaper, range above 0, every seed cheaper",
    "fills": "strict",
    "left out and listed": "coin-days without a clean window or with under 23 hourly funding rates",
    "shown but not judged": "each formula alone, other fill rules, delays and maker fees, real makers",
}


# --- choosing coins, from counts alone ---


def activity(coins: list[str], days: list[date], root: Path) -> dict[str, list]:
    """Trades a day, and the median seconds between book updates. Reads no price, size or side."""
    coin, stamp = re.compile(r'"coin":"([^"]+)"'), re.compile(r'"time":(\d+)')
    trades, waits = dict.fromkeys(coins, 0), {c: [] for c in coins}
    for day in days:
        resent, times = set(), {c: [] for c in coins}
        for line in read_lines(root / "data/live" / str(day)):
            if '"channel":"connected"' in line:
                resent = set(coins)
            elif (found := coin.search(line)) and found[1] in trades:
                if '"channel":"trades"' in line:
                    trades[found[1]] += 0 if found[1] in resent else line.count('"tid"')
                    resent.discard(found[1])
                elif '"channel":"bbo"' in line:
                    times[found[1]].append(int(stamp.search(line)[1]))
        for c in coins:
            waits[c] += np.diff(times[c]).tolist()
    now, why = datetime.now(UTC).isoformat(timespec="seconds"), "Counts of trades and book updates, no prices"
    (root / "exams").mkdir(exist_ok=True)
    with open(root / "exams/opened.jsonl", "a") as f:
        for c in coins:
            f.write(
                json.dumps({"at": now, "coin": c, "day": f"{days[0]} to {days[-1]}", "reason": why}) + "\n"
            )
    return {
        c: [trades[c] / len(days), float(np.median(waits[c])) / 1000 if waits[c] else None] for c in coins
    }


def active(seen: dict[str, list]) -> list[str]:
    return [
        c for c, (n, wait) in seen.items() if n >= FEWEST_TRADES and wait is not None and wait <= SLOWEST_BOOK
    ]


def _ask(question: dict) -> dict:
    head = {"Content-Type": "application/json"}
    request = urllib.request.Request("https://api.hyperliquid.xyz/info", json.dumps(question).encode(), head)
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)


def facts(coins: list[str]) -> dict:
    """What the exchange could change under us: price steps and the fees everyone starts with."""
    decimals = {x["name"]: x["szDecimals"] for x in _ask({"type": "meta"})["universe"]}
    fees = _ask({"type": "userFees", "user": "0x" + "0" * 40})["feeSchedule"]
    return {"decimals": {c: decimals.get(c) for c in coins}, "taker": fees["cross"], "maker": fees["add"]}


# --- the lock ---


def lock(first: date, root: Path = Path(".")) -> None:
    now = datetime.now(UTC)
    if now >= datetime(first.year, first.month, first.day, tzinfo=UTC):
        raise ValueError(f"{first} has already begun")
    if (root / LOCK).exists():
        raise FileExistsError(LOCK)
    whole = FIRST_RECORDED_DAY + timedelta(days=1)  # recording began during the first day
    counted = [whole + timedelta(days=k) for k in range((now.date() - whole).days)]
    seen = activity(_config("coins")["held_out"], counted, root)
    coins = active(seen)
    if len(coins) < FEWEST_COINS:
        raise ValueError(f"only {len(coins)} active coins")
    found = facts(coins)
    if any(found["decimals"][c] != _config("meta")["szDecimals"][c] for c in coins if c in found["decimals"]):
        raise ValueError("the exchange's price steps are not the ones we use")
    record = {"rules": RULES, "first": str(first), "coins": coins, "facts": found, "activity": seen}
    record |= {"at": now.isoformat(timespec="seconds"), "versions": VERSIONS, "files": hashes(root, FILES)}
    with open(root / LOCK, "x") as f:
        f.write(json.dumps(record, indent=1) + "\n")


def check(root: Path = Path(".")) -> dict:
    """The lock, if nothing has changed since: files, rules, versions, or, until the days are over, the
    exchange's own rules."""
    if not (root / LOCK).exists():
        raise PermissionError("the rules are not locked yet")
    locked, now = json.loads((root / LOCK).read_text()), hashes(root, FILES)
    changed = [f for f in now | locked["files"] if now.get(f) != locked["files"].get(f)]
    if changed or locked["rules"] != RULES or locked["versions"] != VERSIONS:
        raise PermissionError(f"changed since the lock: {changed or 'rules or versions'}")
    if (root / OPENED).exists():  # what the exchange does after the last day no longer matters
        return locked
    found = facts(locked["coins"])
    known = {c: n for c, n in found["decimals"].items() if n is not None}  # a delisted coin has none
    if found | {"decimals": locked["facts"]["decimals"] | known} != locked["facts"]:
        raise PermissionError("the exchange changed a price step or a fee: decide by hand")
    return locked


def _days(locked: dict, root: Path) -> list[date]:
    return chosen_days(root, date.fromisoformat(locked["first"]), DAYS)


def open_test(root: Path = Path(".")) -> list[date]:
    """Only after the last day, with everything as locked. Puts the opening on record first."""
    locked = check(root)
    days = _days(locked, root)
    data = hashes(root, [f"data/live/{d}/*" for d in days])
    now = {"days": [str(d) for d in days], "data": data}
    if (root / OPENED).exists():
        then = json.loads((root / OPENED).read_text())
        if {k: then[k] for k in now} != now:
            raise PermissionError("the data changed since the test was opened")
    else:
        at = datetime.now(UTC).isoformat(timespec="seconds")
        (root / OPENED).write_text(json.dumps({"at": at} | now, indent=1) + "\n")
    if not (root / FREEZE).exists():
        (root / FREEZE).write_text(json.dumps({"why": REASON}) + "\n")
    fetch_funding(locked["coins"], days, root, REASON)
    return days


def status(root: Path = Path(".")) -> dict:
    """For the daily look. Reads only Bitcoin's recording, and shows no score."""
    locked, good, bad = check(root), [], []
    day = date.fromisoformat(locked["first"])
    while len(good) < DAYS and datetime.now(UTC).date() > day:
        (good if complete(day, root) else bad).append(str(day))
        day += timedelta(days=1)
    return {"unchanged": True, "days that count": good, "replaced": bad, "still needed": DAYS - len(good)}


# --- playing and judging ---


def funded(coin: str, day: date) -> bool:
    begin = midnight(day)
    times = funding_rates(coin)[:, 0]
    return bool(((times >= begin) & (times < begin + 86_400_000_000)).sum() >= 23)


def outcome(seeds: list[float], interval: list[float]) -> str:
    if min(seeds) > 0 and interval[0] > 0:
        return "Wins"
    return "Matches" if interval[0] > CLOSE else "Behind"


def _against(s: Scores, formula: str, makers: list[str]) -> dict:
    alone = copy.copy(s)
    alone.formulas = [formula]
    return {"lead": alone.lead(makers), "range": _interval(alone, makers, 500, "days")}


def report(folder: Path, days: list[date], pairs: list[tuple[str, date]]) -> dict:
    out, makers = summary(folder, days), [p.stem for p in rehearsal.bots()]
    s, main = Scores(np.load(folder / "recorded_strict.npz")), out["main"]
    del main["go"]  # the rehearsal's rule
    spread = main["interval_by_coin_and_day"]
    ahead = min(main["lead_by_seed"]) > 0 and spread[0] > 0
    verdict = {
        "outcome": outcome(main["lead_by_seed"], spread),
        "ten_percent_mark": ahead and main["lead"] >= 0.1,
    }
    out["against_each"] = {n: _against(s, n, makers) for n in s.formulas}
    out["maker_fee"] = {bps: s.lead(makers, maker_fee=share) for bps, share in MAKER_FEES.items()}
    leads = [x["lead"] for x in out["settings"].values()] + list(out["maker_fee"].values())
    out["settings_ahead"] = [sum(x > 0 for x in leads), len(leads)]
    played = set(zip(s.coin.tolist(), s.day.tolist()))
    out["no_windows"] = [f"{c} {d}" for c, d in pairs if (c, str(d)) not in played]
    return verdict | out


def _pairs(locked: dict, days: list[date]) -> list[tuple[str, date]]:
    return [(c, d) for d in days for c in locked["coins"]]


def play() -> None:
    days = open_test()
    play_all([p for p in _pairs(json.loads(LOCK.read_text()), days) if funded(*p)], OUT, reason=REASON)


def unplayed(folder: Path) -> list[str]:
    """Delays still to play. The strict file is written last, so it means the delay is done."""
    return [d for d in rr.DELAYS if not (folder / f"{d}_strict.npz").exists()]


def judge() -> dict:
    if not OPENED.exists():
        raise PermissionError("the test was never opened")
    if left := unplayed(OUT):
        raise FileNotFoundError(f"play these delays first: {left}")
    days = open_test()
    out = report(OUT, days, _pairs(json.loads(LOCK.read_text()), days))
    with open(RESULT, "x") as f:  # scored once
        f.write(json.dumps(out, indent=1) + "\n")
    return out


def dry(step: int = 1) -> dict:
    day = date(2026, 12, 28)
    pairs = [(c, day) for c in rr.recorded_coins()]
    play_all(pairs, DRY, step)
    return report(DRY, [day], pairs)


if __name__ == "__main__":
    show = lambda x: print(json.dumps(x, indent=1))
    match sys.argv[1:]:
        case ["lock", first]:
            lock(date.fromisoformat(first))
        case ["status"]:
            show(status())
        case ["play"]:
            play()
        case ["judge"]:
            show(judge())
        case ["dry"]:
            show(dry())
        case _:
            sys.exit(__doc__)
