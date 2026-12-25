"""Formula market makers on real markets, and a prediction model with a formula on top.

Every formula sees what the learning agent sees, pays the same costs, and may hedge and stop
quoting. Each is tuned at six bonuses per fill. A larger bonus makes it trade more, which traces out
its cost at every volume.

    python -m skew.real_rules build    cut the tuning and training windows
    python -m skew.real_rules tune     fit the prediction, then tune every formula
"""

import json
import sys
import time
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
from skew.windows import NAMES, VIEW, history_days

BONUSES = (0.0, 0.8, 1.6, 2.4, 3.2, 4.0)  # basis points a fill
RISK = 0.0005  # charge per second for inventory squared, in spreads: the same for every maker
RECORDED = date(2026, 12, 25)  # the one recorded day used for fitting
FIT, FIT_DELAYS = Path("data/windows/fit.pt"), Path("data/windows/fit_delays.pt")
AHEAD = 10  # seconds the prediction looks forward


def fit_days() -> list[date]:
    return [*history_days(), RECORDED]


def prediction_days() -> tuple[list[date], list[date]]:
    """Days to fit the prediction on, and later ones to tune the formula that uses it."""
    days = fit_days()
    split = date(2026, 6, 1)
    return [d for d in days if d < split], [d for d in days if d >= split]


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
    path = CONFIGS / "real_prediction.json"
    if not path.exists():
        return None
    return Prediction(**{k: torch.tensor(v) for k, v in json.loads(path.read_text())["model"].items()})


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


# --- building the windows, and tuning ---


def build() -> None:
    """Cut the fit days, at the recorded delays and at random ones."""
    train, recorded = _config("coins")["train"], recorded_coins()
    quotes = Path("data/tardis/hyperliquid/quotes")
    there = lambda d: [c for c in train if (quotes / f"{d:%Y/%m/%d}/{c}.csv.gz").exists()]
    history = {d: there(d) for d in history_days()}
    for path, seed, count, moving in ((FIT, 1, 24, False), (FIT_DELAYS, 2, 12, True)):
        parts = [
            collect(history, "tardis", seed, count, moving),
            collect({RECORDED: recorded}, "live", seed, 4 * count, moving),
        ]
        labels = [x for _, some in parts for x in some]
        store(path, join([b for b, _ in parts]), labels)
        print(path, len(labels), "windows", flush=True)


def recorded_coins() -> list[str]:
    coins = _config("coins")
    return [c for c in coins["recorded"] if c in coins["train"]]


def rows_on(labels: list[tuple[str, str]], days: list[date]) -> Tensor:
    wanted = {d.isoformat() for d in days}
    return torch.tensor([k for k, (_, day) in enumerate(labels) if day in wanted])


def score(maker: Maker, b: Batch, bonus: float) -> float:
    """Average basis points a window, with the bonus and the inventory charge."""
    total = 0.0
    for k in range(0, len(b.move), 256):
        some = part(b, slice(k, k + 256))
        paid = torch.full((len(some.move),), bonus)
        total += value(table_of(maker, some), some, paid, RISK)[:, CAP].sum().item()
    return total / len(b.move)


TRY_ON, CHECK_ON = 192, 1536  # windows


def _tune_one(job: tuple[str, float, int]) -> dict:
    torch.set_num_threads(2)
    name, bonus, seed = job
    data, labels = fetch(FIT)
    days = prediction_days()[1] if name == "prediction" else fit_days()
    rows, spec, began = rows_on(labels, days), SPECS[name], time.monotonic()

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
    }
    out |= {"minutes": round((time.monotonic() - began) / 60, 1)}
    print(name, json.dumps(out), flush=True)
    return out


RESTARTS = 4


def tune_all(names: list[str]) -> None:
    from concurrent.futures import ProcessPoolExecutor

    if "prediction" in names:
        data, labels = fetch(FIT)
        early, late = (part(data, rows_on(labels, d)) for d in prediction_days())
        model = fit_prediction(early)
        facts = {"explained_earlier": explained(model, early), "explained_later": explained(model, late)}
        print(facts, flush=True)
        shown = {
            k: [round(x, 6) if isinstance(x, float) else x for x in v.tolist()]
            for k, v in vars(model).items()
        }
        (CONFIGS / "real_prediction.json").write_text(
            json.dumps({"model": shown, "inputs": NAMES} | facts) + "\n"
        )
    jobs = [(n, bonus, k) for n in names for bonus in BONUSES for k in range(RESTARTS)]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(_tune_one, jobs))
    path = CONFIGS / "real_rules.json"
    saved = json.loads(path.read_text()) if path.exists() else {"formulas": {}}
    for n in names:
        tries = lambda bonus: [t for j, t in zip(jobs, done) if j[:2] == (n, bonus)]
        saved["formulas"][n] = [max(tries(x), key=lambda t: t["score"]) for x in BONUSES]
    path.write_text(json.dumps(saved, indent=1) + "\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["build"]:
            build()
        case ["tune", *names]:
            tune_all(names or list(SPECS))
        case _:
            sys.exit(__doc__)
