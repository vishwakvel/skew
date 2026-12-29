"""Formula market makers on real markets, and a prediction model with a formula on top.

Every formula sees what the learning agent sees, pays the same costs, and may hedge and stop
quoting. Each is tuned at six bonuses per fill. A larger bonus makes it trade more, which traces out
its cost at every volume.

    python -m skew.real_rules build    cut the tuning and training windows
    python -m skew.real_rules predict  fit the prediction
    python -m skew.real_rules jobs F   list every search as a command, for cloud/run.py
    python -m skew.real_rules gather D keep the best searches
    python -m skew.real_rules bands F  list the searches for each range of spreads
    python -m skew.real_rules pick D   keep the best setting for each range

Set SKEW_DELAY to 0, 100, 500 or 1000 (milliseconds in all) to do the same for another delay.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from skew import baselines
from skew.baselines import Maker, Spec, _columns, _off_past, gated_rule, tune
from skew.data import CONFIGS, _config
from skew.replay import Batch, collect, fetch, join, part, store, value
from skew.views import CAP, Quote, View
from skew.windows import NAMES, ORDER_DELAY_US, VIEW, history_days

BONUSES = (0.0, 0.8, 1.6, 2.4, 3.2, 4.0)  # basis points a fill
RISK = 0.0005  # charge per second for inventory squared, in spreads: the same for every maker
RECORDED = date(2026, 12, 25)  # the one recorded day used for fitting
# How late news reaches us (None: as recorded, about 350 ms), and how long an order takes to land.
DELAYS = {
    "recorded": (None, ORDER_DELAY_US),
    "0": (0, 0),
    "100": (50_000, 50_000),
    "500": (300_000, 200_000),
    "1000": (800_000, 200_000),
}
SETTING = os.environ.get("SKEW_DELAY", "recorded")
if SETTING not in DELAYS:
    raise ValueError(f"unknown delay {SETTING!r}")
_END = "" if SETTING == "recorded" else f"_{SETTING}"
FIT, FIT_DELAYS = Path(f"data/windows/fit{_END}.pt"), Path("data/windows/fit_delays.pt")
RULES, PREDICTION = CONFIGS / f"real_rules{_END}.json", CONFIGS / f"real_prediction{_END}.json"
BANDS = CONFIGS / f"real_bands{_END}.json"
WINDOWS_A_DAY, RESTARTS = (24, 4) if SETTING == "recorded" else (8, 2)
AHEAD = 10  # seconds the prediction looks forward


LATER = "2026-06-01"  # the prediction is fitted before this day, and the formula using it tuned after


def rows_of(labels: list[tuple[str, str]], later: bool) -> Tensor:
    """Windows from the later days, or from the earlier ones. Never from a day kept for choosing."""
    if max(day for _, day in labels) > RECORDED.isoformat():
        raise ValueError("these windows include days kept for choosing or testing")
    rows = [k for k, (_, day) in enumerate(labels) if (day >= LATER) == later]
    if not rows:
        raise ValueError("no windows on those days")
    return torch.tensor(rows)


# --- seeing a recorded market the way a dealer sees the simulated one ---


@dataclass
class RealView(View):
    imbalance: Tensor
    btc_1: Tensor
    btc_5: Tensor
    seen: Tensor  # every input: [moment, NAMES]


def view_of(b: Batch) -> RealView:
    """Every second of every window as one game, with a seat for each inventory from -6 to 6."""
    seen = b.seen.flatten(0, 1)
    one = {n: seen[:, k, None] for k, n in enumerate(NAMES) if n in VIEW[6:]}
    pair = lambda k: seen[:, None, k : k + 2]
    inv = torch.arange(-CAP, CAP + 1.0).expand(len(seen), -1)
    unknown = torch.zeros(len(seen), 1)  # our own quotes and trades: no formula uses them
    own = dict.fromkeys(("won", "share"), unknown) | dict.fromkeys(("mine", "mine_slow"), unknown[..., None])
    extra = {n: seen[:, NAMES.index(n), None] for n in ("imbalance", "btc_1", "btc_5")}
    return RealView(
        inv=inv, best=pair(0), best_fast=pair(2), best_slow=pair(4), seen=seen, **one, **own, **extra
    )


def table_of(maker: Maker, b: Batch) -> Tensor:
    """A formula's answers for every second and inventory: [window, second, 13, 5]."""
    v = view_of(b)
    q = maker(v)
    columns = [torch.broadcast_to(x, v.inv.shape) for x in (q.ask, q.bid, q.hedge, q.ask_off, q.bid_off)]
    return torch.stack(columns, -1).view(*b.move.shape, 2 * CAP + 1, 5)


# --- the tuned rule ---


def real_rule(p: Tensor) -> Maker:
    """The simulator's best rule, which also leans with the order book, the last few seconds and
    Bitcoin, and widens when Bitcoin moves."""
    base = gated_rule(p[..., :-5])

    def quote(v: RealView) -> Quote:
        book, recent, btc_1, btc_5, wide = _columns(p[..., -5:], v)
        up = book * v.imbalance + recent * v.ret_fast + btc_1 * v.btc_1 + btc_5 * v.btc_5
        return _shifted(base(v), up, wide * v.btc_5.abs(), p[..., 11])

    return quote


def _shifted(q: Quote, up: Tensor, wider: Tensor, cutoff: Tensor) -> Quote:
    """Move both quotes with an expected rise, and keep the off switches in step with them."""
    ask, bid = up + wider, wider - up
    return Quote(q.ask + ask, q.bid + bid, q.hedge, q.ask_off + 20 * ask, q.bid_off + 20 * bid)


# --- prediction + rule ---


@dataclass
class Prediction:
    centre: Tensor
    scale: Tensor
    weights: Tensor  # [input, 2]: the coming move, and its size, in spreads

    def __call__(self, seen: Tensor) -> Tensor:
        return self._inputs(seen) @ self.weights

    def _inputs(self, seen: Tensor) -> Tensor:
        z = ((seen - self.centre) / self.scale).clamp(-5, 5)
        return torch.cat([z, z.abs(), torch.ones_like(z[..., :1])], -1)


def _coming_move(b: Batch) -> Tensor:
    """From the middle a quote is set around to the middle `AHEAD` seconds after it lands."""
    total = torch.cat([torch.zeros(len(b.move), 1), b.move.cumsum(1)], 1)
    ahead = total[:, AHEAD:] - total[:, :-AHEAD] + b.stale[:, : b.move.shape[1] - AHEAD + 1]
    return (ahead / b.spread_bps[:, None]).clamp(-20, 20)


def fit_prediction(b: Batch, penalty: float = 1e-3) -> Prediction:
    """Ridge regression."""
    y = _coming_move(b)
    x = b.seen[:, : y.shape[1]]
    flat = x[::4].flatten(0, 1)
    model = Prediction(flat.mean(0), flat.std(0).clamp(min=1e-3), torch.zeros(0))
    square, cross, n = 0.0, 0.0, 0
    for rows, target in zip(x.split(500), y.split(500)):
        z = model._inputs(rows).flatten(0, 1).double()
        t = target.flatten().double()
        square, cross, n = square + z.T @ z, cross + z.T @ torch.stack([t, t.abs()], 1), n + len(z)
    ridge = penalty * n * torch.eye(len(square), dtype=torch.float64)
    ridge[-1, -1] = 0
    model.weights = torch.linalg.solve(square + ridge, cross).float()
    return model


def explained(model: Prediction, b: Batch) -> float:
    """Share of the coming moves' variance that the model explains."""
    y = _coming_move(b)
    guess = model(b.seen[:, : y.shape[1]])[..., 0]
    return 1 - ((y - guess) ** 2).mean().item() / (y**2).mean().item()


@cache
def _saved_prediction() -> Prediction | None:
    if not PREDICTION.exists():
        return None
    return Prediction(**{k: torch.tensor(v) for k, v in json.loads(PREDICTION.read_text())["model"].items()})


def prediction_rule(p: Tensor) -> Maker:
    """No learning beyond the regression: lean with the predicted move, widen with its predicted
    size, and stop a side whose next fill looks too bad."""

    def quote(v: RealView) -> Quote:
        c = _columns(p, v)
        model = _saved_prediction()
        guess = model(v.seen) if model else torch.zeros(len(v.seen), 2)
        up, size = guess[:, 0, None], guess[:, 1, None]
        width = torch.maximum(c[0] + c[1] * v.best_slow.mean(-1), c[2]) + c[3] * size
        lean = c[4] * v.inv - c[5] * up
        ask, bid = width - lean, width + lean
        danger = lambda bad, side: 20 * (bad + c[8] * size - c[7] + side * c[9] * v.inv)
        q = _off_past(c[10], ask, bid, c[11] * (v.inv.abs() - c[6]))
        ask_off = torch.maximum(q.ask_off, danger(up, 1))
        return Quote(q.ask, q.bid, q.hedge, ask_off, torch.maximum(q.bid_off, danger(-up, -1)))

    return quote


_gated = baselines.SPECS["gated"]
SPECS = {n: baselines.SPECS[n] for n in ("fixed", "as", "glft")} | {
    "rule": Spec(
        real_rule,
        torch.cat([_gated.start, torch.tensor([0.1, 0.05, 0.03, 0.03, 0.0])]),
        torch.cat([_gated.width, torch.tensor([0.2, 0.1, 0.1, 0.1, 0.05])]),
    ),
    "prediction": Spec(
        prediction_rule,
        torch.tensor([0.2, 0.6, 0.3, 0.1, 0.12, 0.5, 4.0, 3.0, 0.0, 0.1, 5.0, 2.0]),
        torch.tensor([0.4, 0.5, 0.2, 0.2, 0.08, 0.5, 1.2, 2.0, 0.4, 0.2, 3.0, 1.2]),
    ),
}


# The bonus and the taker fee are in basis points but settings are in spreads, so one setting cannot
# suit every coin. So each formula is also tuned for each sixth of the fit windows by spread. These
# are the versions the agent is compared with. For other delays, only the two strongest are.
EDGES = (1.23, 2.21, 3.19, 4.5, 7.15)  # basis points
BAND_BONUSES = (0.8, 1.6, 2.0, 2.4, 3.2, 4.0)


def band_of(b: Batch) -> Tensor:
    """Which range each window's spread is in. The spread is measured before its first decision."""
    return torch.bucketize(b.spread_bps.contiguous(), torch.tensor(EDGES))


def banded_table(name: str, row: dict, b: Batch) -> Tensor:
    """Every window played with the settings of its own range. None: that range is not worth quoting."""
    out = torch.zeros(*b.move.shape, 2 * CAP + 1, 5)
    out[..., 2], out[..., 3:] = -50.0, 50.0
    bands = band_of(b)
    for band in bands.unique().tolist():
        if row["bands"][band] is not None:
            rows = (bands == band).nonzero()[:, 0]
            maker = SPECS[name].build(torch.tensor(row["bands"][band]))
            out[rows] = table_of(maker, part(b, rows))
    return out


# --- building the windows, and tuning ---


def build() -> None:
    """Cut the fit days, at the recorded delays and at random ones."""
    train, recorded = _config("coins")["train"], recorded_coins()
    quotes = Path("data/tardis/hyperliquid/quotes")
    there = lambda d: [c for c in train if (quotes / f"{d:%Y/%m/%d}/{c}.csv.gz").exists()]
    history = {d: there(d) for d in history_days()}
    sets = [(FIT, 1, WINDOWS_A_DAY, False), (FIT_DELAYS, 2, 12, True)]
    delays = dict(zip(("info_delay_us", "order_delay_us"), DELAYS[SETTING]))
    for path, seed, count, moving in sets if SETTING == "recorded" else sets[:1]:
        parts = [
            collect(history, "tardis", seed, count, moving, **delays),
            collect({RECORDED: recorded}, "live", seed, 4 * count, moving, **delays),
        ]
        labels = [x for _, some in parts for x in some]
        store(path, join([b for b, _ in parts]), labels)
        print(path, len(labels), "windows", flush=True)


def recorded_coins() -> list[str]:
    coins = _config("coins")
    return [c for c in coins["recorded"] if c in coins["train"]]


def score(maker: Maker, b: Batch, bonus: float) -> float:
    """Average basis points a window, with the bonus and the inventory charge."""
    total = 0.0
    for k in range(0, len(b.move), 256):
        some = part(b, slice(k, k + 256))
        paid = torch.full((len(some.move),), bonus)
        total += value(table_of(maker, some), some, paid, RISK)[:, CAP].sum().item()
    return total / len(b.move)


TRY_ON, CHECK_ON, FINAL_ON = 192, 1536, 4096  # windows


def _rows_for(name: str, data: Batch, labels: list[tuple[str, str]], band: int | None) -> Tensor:
    rows = rows_of(labels, later=True) if name == "prediction" else torch.arange(len(labels))
    return rows if band is None else rows[band_of(data)[rows] == band]


def _tune_one(job: tuple[str, float, int], band: int | None = None) -> dict:
    torch.set_num_threads(2)
    name, bonus, seed = job
    data, labels = fetch(FIT)
    rows = _rows_for(name, data, labels, band)
    spec, began = SPECS[name], time.monotonic()

    def scorer(settings: Tensor, at: int) -> Tensor:
        n = TRY_ON if len(settings) > 2 else CHECK_ON
        pick = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(at))[:n]]
        some = part(data, pick.sort().values)
        if len(settings) == 2 and torch.equal(settings[0], settings[1]):
            return torch.full((2,), score(spec.build(settings[0]), some, bonus))
        return torch.tensor([score(spec.build(p), some, bonus) for p in settings])

    pop = 40 if len(spec.start) > 6 else 24
    t = tune(spec.start, spec.width, scorer, seed, pop=pop, updates=8, max_rounds=8)
    out = asdict(t) | {
        "settings": [round(x, 5) for x in t.settings.tolist()],
        "restart": seed,
        "bonus": bonus,
        "band": band,
    }
    out |= {"minutes": round((time.monotonic() - began) / 60, 1)}
    print(name, json.dumps(out), flush=True)
    return out


def predict() -> None:
    """Fit the prediction on the earlier days and report how well it does on the later ones."""
    data, labels = fetch(FIT)
    early, late = (part(data, rows_of(labels, later)) for later in (False, True))
    model = fit_prediction(early)
    facts = {"explained_earlier": explained(model, early), "explained_later": explained(model, late)}
    print(facts, flush=True)
    shown = {
        k: [[float(f"{y:.6g}") for y in x] if isinstance(x, list) else float(f"{x:.6g}") for x in v.tolist()]
        for k, v in vars(model).items()
    }
    PREDICTION.write_text(json.dumps({"model": shown, "inputs": NAMES} | facts) + "\n")


def jobs() -> list[dict]:
    """One command for every search, to run anywhere."""
    return [
        {
            "name": f"{n}_{bonus}_{k}",
            "args": ["skew.real_rules", "one", n, str(bonus), str(k), "{out}"],
            "env": {"SKEW_DELAY": SETTING},
            "data": [FIT.name],
        }
        for n in SPECS
        for bonus in BONUSES
        for k in range(RESTARTS)
    ]


def band_jobs() -> list[dict]:
    return [
        {
            "name": f"{n}_{bonus}_{k}_{band}",
            "args": ["skew.real_rules", "one", n, str(bonus), str(k), "{out}", str(band)],
            "env": {"SKEW_DELAY": SETTING},
            "data": [FIT.name],
        }
        for n in (SPECS if SETTING == "recorded" else ("rule", "prediction"))
        for bonus in BAND_BONUSES
        for k in range(2)
        for band in range(len(EDGES) + 1)
    ]


def _rescore(t: dict) -> dict:
    torch.set_num_threads(2)
    data, labels = fetch(FIT)
    rows = _rows_for(t["name"], data, labels, t.get("band"))
    pick = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(-1))[:FINAL_ON]]
    some = part(data, pick.sort().values)
    return t | {"score": score(SPECS[t["name"]].build(torch.tensor(t["settings"])), some, t["bonus"])}


def gather(folder: Path) -> None:
    """Score every search on the same fresh windows, and keep the best for each formula and bonus."""
    tries = [
        json.loads(p.read_text()) | {"name": n} for n in SPECS for p in sorted(folder.glob(f"{n}_*.json"))
    ]
    if len(tries) != len(jobs()):
        raise ValueError(f"{len(tries)} searches, not {len(jobs())}")
    with ProcessPoolExecutor(4) as pool:
        tries = list(pool.map(_rescore, tries))
    found = {}
    for n in SPECS:
        found[n] = []
        for x in BONUSES:
            same = [t for t in tries if (t["name"], t["bonus"]) == (n, x)]
            scores = [round(t["score"], 2) for t in same]
            found[n].append(max(same, key=lambda t: t["score"]) | {"tries": scores})
            print(n, x, sorted(scores), flush=True)
    RULES.write_text(json.dumps({"formulas": found}, indent=1) + "\n")


@torch.no_grad()
def _pick_one(job: tuple[str, float, int, list[list[float]]]) -> tuple[list[float] | None, float]:
    """The best of some settings for one range, on fit windows. None if even that one loses."""
    torch.set_num_threads(1)
    name, bonus, band, tries = job
    data, labels = fetch(FIT)
    rows = _rows_for(name, data, labels, band)
    pick = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(-1))[:3000]]
    some = part(data, pick.sort().values)
    scores = [score(SPECS[name].build(torch.tensor(t)), some, bonus) for t in tries]
    best = max(range(len(tries)), key=scores.__getitem__)
    return (tries[best] if scores[best] > 0 else None), round(scores[best], 3)


def pick(folder: Path) -> None:
    """Choose between both searches for a range and the settings already found without ranges."""
    names = list(dict.fromkeys(j["args"][2] for j in band_jobs()))
    searched = {j["name"]: json.loads((folder / f"{j['name']}.json").read_text()) for j in band_jobs()}
    usual = json.loads((CONFIGS / "real_rules.json").read_text())["formulas"]
    work = [
        (
            n,
            x,
            q,
            [searched[f"{n}_{x}_{k}_{q}"]["settings"] for k in (0, 1)] + [t["settings"] for t in usual[n]],
        )
        for n in names
        for x in BAND_BONUSES
        for q in range(len(EDGES) + 1)
    ]
    with ProcessPoolExecutor(6) as pool:
        got = dict(zip([w[:3] for w in work], pool.map(_pick_one, work)))
    found = {
        n: [
            {"bonus": x} | dict(zip(("bands", "scores"), zip(*(got[n, x, q] for q in range(len(EDGES) + 1)))))
            for x in BAND_BONUSES
        ]
        for n in names
    }
    BANDS.write_text(json.dumps({"edges": EDGES, "formulas": found}, indent=1) + "\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["build"]:
            build()
        case ["predict"]:
            predict()
        case ["jobs", path]:
            Path(path).write_text(json.dumps(jobs()))
        case ["one", name, bonus, seed, folder]:
            t = _tune_one((name, float(bonus), int(seed)))
            (Path(folder) / f"{name}_{bonus}_{seed}.json").write_text(json.dumps(t))
        case ["bands", path]:
            Path(path).write_text(json.dumps(band_jobs()))
        case ["one", name, bonus, seed, folder, band]:
            t = _tune_one((name, float(bonus), int(seed)), int(band))
            (Path(folder) / f"{name}_{bonus}_{seed}_{band}.json").write_text(json.dumps(t))
        case ["gather", folder]:
            gather(Path(folder))
        case ["pick", folder]:
            pick(Path(folder))
        case _:
            sys.exit(__doc__)
