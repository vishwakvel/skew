"""The simulator exam: rules fixed beforehand, opened once.

python -m skew.exam lock-code     before the final training
python -m skew.exam lock-agents   after it
python -m skew.exam open          refuses if anything changed or it was opened before
python -m skew.exam rehearse      the same steps, smaller, on development rivals and training coins
"""

import hashlib
import json
import platform
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from skew.agent import load
from skew.attack import fixed_attack, search_network, search_rule
from skew.baselines import SPECS, Maker
from skew.data import CONFIGS
from skew.retired import RETIRED
from skew.rivals import DEVELOPMENT, RIVALS, TRAINING
from skew.sim import MARKETS, Market
from skew.train import rival_rule

ROOT = CONFIGS.parent
# the second exam: the first is kept in exams/first
LOCK, RESULT = "exams/sim_exam_2.json", "exams/sim_exam_2_result.json"
JOURNAL = "exams/sim_exam_2_jobs.jsonl"
TEST_MARKETS = CONFIGS / "markets_heldout.json"
LEAD, KINDS_NEEDED = 0.10, 6
WORST_ATTACK, NORMAL_LOSS = 0.0, 0.05
PASS_MARKS = {
    "lead over the best rule version": LEAD,
    "lead without the best rival type": LEAD,
    "95% interval across seeds": "above 0",
    "rival types won, of 8": KINDS_NEEDED,
    "every seed": "ahead",
    "worst score under attack": WORST_ATTACK,
    "most normal score lost to attack training": NORMAL_LOSS,
}


class Changed(RuntimeError):
    """The project is not what was locked."""


# --- verdicts ---


def verdict(agents: list[dict[str, float]], rules: list[dict[str, float]]) -> dict:
    """One row per training seed and one per rule version: average score against each rival type."""
    kinds = list(agents[0])
    rl = np.array([[a[k] for k in kinds] for a in agents])
    ours = np.array([[r[k] for k in kinds] for r in rules])
    version = int(ours.mean(1).argmax())  # chosen on the exam itself, which favours the rule
    rule = ours[version]
    leads = rl.mean(1) / rule.mean() - 1
    half = stats.t.ppf(0.975, len(leads) - 1) * leads.std(ddof=1) / len(leads) ** 0.5
    gaps = rl.mean(0) - rule
    rest = np.arange(len(kinds)) != gaps.argmax()
    without = rl.mean(0)[rest].mean() / rule[rest].mean() - 1
    won = int((gaps > 0).sum())
    checks = {
        "lead": bool(leads.mean() >= LEAD),
        "interval above 0": bool(leads.mean() - half > 0),
        "lead without best type": bool(without >= LEAD),
        "types won": won >= KINDS_NEEDED,
        "every seed ahead": bool((leads > 0).all()),
        "the rule scores above 0": bool(rule.mean() > 0),  # or a percentage means nothing
    }
    return {
        "lead": float(leads.mean()),
        "interval": [float(leads.mean() - half), float(leads.mean() + half)],
        "lead_by_seed": leads.tolist(),
        "best_kind": kinds[int(gaps.argmax())],
        "lead_without_best_kind": float(without),
        "kinds_won": won,
        "rule_version": version,
        "rl_score": float(rl.mean()),
        "rule_score": float(rule.mean()),
        "checks": checks,
        "passed": all(checks.values()),
    }


def attack_verdict(attacked: list[list[float]], before: list[float], after: list[float]) -> dict:
    """Scores under attack per agent, and normal scores before and after attack training."""
    scores = [s for row in attacked for s in row if s is not None]
    if not np.isfinite([*scores, *before, *after]).all():
        raise ValueError("a score is not a number")
    worst = min(scores)
    lost = max(1 - a / b for a, b in zip(after, before))
    checks = {"worst score": worst >= WORST_ATTACK, "normal score kept": lost <= NORMAL_LOSS}
    return {"worst": worst, "most_lost": lost, "checks": checks, "passed": all(checks.values())}


# --- playing ---


@dataclass
class Scores:
    total: Tensor  # one per game
    coin: Tensor

    @property
    def mean(self) -> float:
        return self.total.mean().item()

    @property
    def error(self) -> float:
        return self.total.std().item() / len(self.total) ** 0.5


@torch.no_grad()
def _score(maker: Maker, rivals: Sequence[str], games: int, seed: int, markets: Path, steps=300) -> Scores:
    m, total = Market(games, rivals, seed, markets, rival_rule=rival_rule()), torch.zeros(games)
    for _ in range(steps):
        total = total + m.step(maker(m.view()))
    return Scores(total, m.coin)


def by_kind(
    makers: dict[str, Callable[[], Maker]],
    kinds: Sequence[str],
    games: int,
    seed: int,
    markets: Path = MARKETS,
) -> dict[str, dict[str, Scores]]:
    """Every maker plays the same games against each rival type in turn."""
    return {
        name: {k: _score(fresh(), (k,), games, seed + i, markets) for i, k in enumerate(kinds)}
        for name, fresh in makers.items()
    }


def formulas(name: str) -> dict[str, Callable[[], Maker]]:
    """Every tuned version of one formula."""
    found = json.loads((CONFIGS / "rules.json").read_text())[name]
    build = SPECS[name.split("_")[-1]].build
    return {f"{name}_{i}": (lambda s=torch.tensor(t["settings"]): build(s)) for i, t in enumerate(found)}


# --- the lock ---


def _hashes(root: Path, patterns: Sequence[str]) -> dict[str, str]:
    files = sorted(f for p in patterns for f in root.glob(p))
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


PARTS = {
    "code": ("src/skew/*.py", "configs/*.json", "attackers/*.pt", "pyproject.toml", "uv.lock"),
    "agents": ("agents/*.pt",),
}


VERSIONS = {"python": platform.python_version(), "torch": torch.__version__, "machine": platform.machine()}


def _compare(root: Path, part: str, locked: dict) -> None:
    if part not in locked:
        raise Changed(f"{part} not locked")
    now, then = _hashes(root, PARTS[part]), locked[part]["files"]
    changed = [f for f in now | then if now.get(f) != then.get(f)]
    if changed:
        raise Changed(f"changed since the lock: {changed}")
    if locked[part]["versions"] != VERSIONS:
        raise Changed("Python, torch or the machine changed since the lock")


def _read(root: Path) -> dict:
    path = root / LOCK
    return json.loads(path.read_text()) if path.exists() else {}


def lock(root: Path, part: str) -> None:
    locked = _read(root)
    if part in locked:
        raise FileExistsError(f"{part} is already locked")
    if part == "agents":
        _compare(root, "code", locked)
    files = _hashes(root, PARTS[part])
    if not files:
        raise Changed(f"no {part} to lock")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    locked |= {"pass_marks": PASS_MARKS, part: {"at": now, "versions": VERSIONS, "files": files}}
    (root / LOCK).parent.mkdir(exist_ok=True)
    (root / LOCK).write_text(json.dumps(locked, indent=1) + "\n")


def verify(root: Path) -> None:
    locked = _read(root)
    for part in PARTS:
        _compare(root, part, locked)


def start(root: Path) -> Path:
    """Claim the one attempt. A crashed attempt may be picked up again, a finished one may not."""
    verify(root)
    path = root / RESULT
    if path.exists():
        if "main" in json.loads(path.read_text()):
            raise FileExistsError("the exam has already been taken")
    else:
        path.write_text(json.dumps({"opened": datetime.now(UTC).isoformat(timespec="seconds")}) + "\n")
    return path


# --- readiness, checked before anything is claimed ---


def hidden() -> dict:
    from skew.hidden import HIDDEN

    if len(HIDDEN) != 8 or set(HIDDEN) & {*TRAINING, *DEVELOPMENT, *RETIRED}:
        raise Changed("there must be 8 hidden rivals with names of their own")
    return HIDDEN


def check_markets(path: Path) -> None:
    held_out = json.loads((CONFIGS / "coins.json").read_text())["held_out"]
    if not path.exists() or not (found := json.loads(path.read_text())) or not set(found) <= set(held_out):
        raise Changed("the test coins' market settings are missing or wrong")


@torch.no_grad()
def check_agents(folder: Path, kinds: Sequence[str], markets: Path, pairs: int = 5) -> None:
    """Every agent loads, differs from the others and can play every rival type. Shows no scores."""
    finals = sorted(f.stem for f in folder.glob("final_*.pt"))
    names = [*finals, *(f.replace("final", "base") for f in finals)]
    if len(finals) != pairs or {f.stem for f in folder.glob("*.pt")} != set(names):
        raise Changed(f"need exactly {pairs} pairs of base and final agents")
    weights = [load(folder / f"{n}.pt").out.weight for n in names]
    if any(torch.equal(a, b) for a, b in combinations(weights, 2)):
        raise Changed("two agents are identical")
    for name in names:
        for kind in kinds:
            if not torch.isfinite(_score(_maker(name, folder)(), (kind,), 40, 1, markets, 25).total).all():
                raise Changed(f"{name} cannot play {kind}")


# --- sitting the exam ---

SEARCHES = (
    ("give away", 0),
    *((kind, seed) for kind in ("rule", "network", "honest network") for seed in (11, 12)),
)
CANDIDATES = ("rule", "gated", "hardened_gated")  # whichever does best on the exam is the opponent


def versions() -> dict[str, list[str]]:
    """Every tuned version of each formula. "earlier_" ones were tuned for the first exam."""
    rules = json.loads((CONFIGS / "rules.json").read_text())
    groups = (*SPECS, "hardened_gated")
    return {g: [v for f in (g, f"earlier_{g}") if f in rules for v in formulas(f)] for g in groups}


@dataclass(frozen=True)
class Sizes:
    games: int = 20_000  # per maker and rival type
    searches: tuple[tuple[str, int], ...] = SEARCHES
    victims: int = 3
    rounds: int = 6
    episodes: int = 150


def _maker(name: str, folder: Path) -> Callable[[], Maker]:
    """A formula version such as rule_0, or a saved agent such as final_1."""
    formula = name.rsplit("_", 1)[0]
    if formula.split("_")[-1] in SPECS:
        return formulas(formula)[name]
    return load(folder / f"{name}.pt").requires_grad_(False).maker


def _join_hidden() -> None:
    try:
        from skew.hidden import HIDDEN
    except ModuleNotFoundError:
        return
    RIVALS.update(HIDDEN)


def _play_one(name: str, kind: str, seed: int, folder: Path, markets: Path, sizes: Sizes) -> dict:
    _join_hidden()
    torch.set_num_threads(2)
    s = _score(_maker(name, folder)(), (kind,), sizes.games, seed, markets)
    coins = list(json.loads(markets.read_text()))
    n = len(coins)
    by_coin = torch.zeros(n).index_add_(0, s.coin, s.total) / torch.bincount(s.coin, minlength=n)
    return {"mean": s.mean, "error": s.error, "by_coin": dict(zip(coins, by_coin.tolist()))}


def _attack_one(name: str, kind: str, seed: int, folder: Path, markets: Path, sizes: Sizes) -> dict:
    torch.set_num_threads(1)
    victim = _maker(name, folder)
    match kind:
        case "give away":
            a = fixed_attack(victim, markets)
        case "rule":
            a = search_rule(victim, seed, sizes.rounds, markets=markets)
        case _:
            a = search_network(victim, seed, kind == "honest network", sizes.episodes, markets=markets)
    row = {"victim": name, "attacker": kind, "seed": seed}
    if a is None:  # no attacker of this kind could break even
        return row | {"score": None}
    return row | {
        "score": a.victim_score,
        "error": a.error,
        "attacker_profit": a.profit,
        "games_searched": a.games_played,
    }


def _run(task: Callable, jobs: list[tuple], common: tuple, workers: int, journal: Path) -> dict[tuple, dict]:
    """Do every job once. Each result is saved as it arrives, so a crash loses only unfinished ones."""
    done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            if row["task"] == task.__name__:
                done[tuple(row["job"])] = row["result"]
    with ProcessPoolExecutor(workers) as pool, open(journal, "a") as f:
        waiting = {pool.submit(task, *job, *common): job for job in jobs if job not in done}
        for finished in as_completed(waiting):
            job = waiting[finished]
            done[job] = finished.result()
            f.write(json.dumps({"task": task.__name__, "job": job, "result": done[job]}) + "\n")
            f.flush()
    return {job: done[job] for job in jobs}


def sit(
    folder: Path,
    kinds: Sequence[str],
    markets: Path,
    seed: int,
    journal: Path,
    sizes: Sizes = Sizes(),
    workers: int = 5,
) -> dict:
    """Both parts of the exam, for agents saved as base_N.pt and final_N.pt."""
    common = (folder, markets, sizes)
    finals = sorted(f.stem for f in folder.glob("final_*.pt"))
    bases = [f.replace("final", "base") for f in finals]
    tuned = versions()
    names = [*finals, *bases, *(v for group in tuned.values() for v in group)]
    jobs = [(n, k, seed + i) for n in names for i, k in enumerate(kinds)]
    played = _run(_play_one, jobs, common, workers, journal)
    table = {n: {k: played[n, k, seed + i] for i, k in enumerate(kinds)} for n in names}
    scores = {n: {k: r["mean"] for k, r in row.items()} for n, row in table.items()}
    average = lambda n: float(np.mean(list(scores[n].values())))
    best = {f: max(v, key=average) for f, v in tuned.items()}
    opponents = [v for f in CANDIDATES for v in tuned[f]]
    judge = lambda group: verdict([scores[n] for n in finals], [scores[n] for n in group])
    result = judge(opponents)
    opponent = opponents[result["rule_version"]]
    main = {
        "verdict": result | {"opponent": opponent},
        "lead_over_each_formula": {f: judge(v)["lead"] for f, v in tuned.items()},
        "table": table,
    }

    victims = [*finals[: sizes.victims], *dict.fromkeys((opponent, best["hardened_gated"]))]
    jobs = [(v, k, s) for v in victims for k, s in sizes.searches]
    rows = _run(_attack_one, jobs, common, min(8, 2 * workers), journal)
    attacked = [[rows[v, k, s]["score"] for k, s in sizes.searches] for v in finals[: sizes.victims]]
    judged = attack_verdict(attacked, [average(n) for n in bases], [average(n) for n in finals])
    return {"main": main, "attack": {"verdict": judged, "searches": list(rows.values())}}


def main(command: str) -> None:
    show = lambda out: print(json.dumps({p: out[p]["verdict"] for p in ("main", "attack")}, indent=1))
    agents = ROOT / "agents"
    match command:
        case "lock-code":
            hidden()
            check_markets(TEST_MARKETS)
            json.loads((CONFIGS / "recipe.json").read_text())
            lock(ROOT, "code")
        case "lock-agents" | "open":
            kinds = tuple(hidden())
            check_markets(TEST_MARKETS)
            _join_hidden()
            check_agents(agents, kinds, TEST_MARKETS)
            if command == "lock-agents":
                return lock(ROOT, "agents")
            path = start(ROOT)
            out = sit(agents, kinds, TEST_MARKETS, 6_100_000_000, ROOT / JOURNAL)
            path.write_text(json.dumps(json.loads(path.read_text()) | out, indent=1) + "\n")
            show(out)
        case "rehearse":
            folder = ROOT / "data/agents/rehearsal"
            check_agents(folder, DEVELOPMENT, MARKETS, pairs=3)
            small = Sizes(games=3000, searches=SEARCHES[::2], victims=2, rounds=2, episodes=30)
            show(sit(folder, DEVELOPMENT, MARKETS, 4_000_000_000, folder / "jobs.jsonl", small))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "")
