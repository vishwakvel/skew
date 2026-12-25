"""The simulator exam: rules fixed beforehand, opened once.

python -m skew.exam lock-code     before the final training
python -m skew.exam lock-agents   after it
python -m skew.exam open          refuses if anything changed or it was opened before
python -m skew.exam rehearse      the same steps, smaller, on development rivals and training coins
"""

import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from skew.agent import load
from skew.attack import search_network, search_rule
from skew.baselines import SPECS, Maker
from skew.data import CONFIGS
from skew.rivals import DEVELOPMENT, RIVALS
from skew.sim import MARKETS, Market
from skew.train import rival_rule

ROOT = CONFIGS.parent
LOCK, RESULT = "exams/sim_exam.json", "exams/sim_exam_result.json"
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
    worst = min(map(min, attacked))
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
def _score(maker: Maker, rivals: Sequence[str], games: int, seed: int, markets: Path) -> Scores:
    m, total = Market(games, rivals, seed, markets, rival_rule=rival_rule()), torch.zeros(games)
    for _ in range(300):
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
    build = SPECS[name.removeprefix("hardened_")].build
    return {f"{name}_{i}": (lambda s=torch.tensor(t["settings"]): build(s)) for i, t in enumerate(found)}


# --- the lock ---


def _hashes(root: Path, patterns: Sequence[str]) -> dict[str, str]:
    files = sorted(f for p in patterns for f in root.glob(p))
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


PARTS = {"code": ("src/skew/*.py", "configs/*.json"), "agents": ("agents/*.pt",)}


def _compare(root: Path, part: str, locked: dict) -> None:
    if part not in locked:
        raise Changed(f"{part} not locked")
    now, then = _hashes(root, PARTS[part]), locked[part]["files"]
    changed = [f for f in now | then if now.get(f) != then.get(f)]
    if changed:
        raise Changed(f"changed since the lock: {changed}")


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
    locked |= {"pass_marks": PASS_MARKS, part: {"at": now, "files": files}}
    (root / LOCK).parent.mkdir(exist_ok=True)
    (root / LOCK).write_text(json.dumps(locked, indent=1) + "\n")


def verify(root: Path) -> None:
    locked = _read(root)
    for part in PARTS:
        _compare(root, part, locked)


def start(root: Path) -> Path:
    """Claim the one and only attempt."""
    verify(root)
    path = root / RESULT
    with open(path, "x") as f:
        json.dump({"opened": datetime.now(UTC).isoformat(timespec="seconds")}, f)
    return path


# --- sitting the exam ---

SEARCHES = tuple((kind, seed) for kind in ("rule", "network", "honest network") for seed in (1, 2))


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
    if formula.removeprefix("hardened_") in SPECS:
        return formulas(formula)[name]
    return load(folder / f"{name}.pt").requires_grad_(False).maker


def _join_hidden() -> None:
    try:
        from skew.hidden import HIDDEN
    except ModuleNotFoundError:
        return
    RIVALS.update(HIDDEN)


def _play_one(job) -> tuple[str, str, float, float, list[float]]:
    name, folder, kind, games, seed, markets = job
    _join_hidden()
    torch.set_num_threads(2)
    s = _score(_maker(name, folder)(), (kind,), games, seed, markets)
    n = len(json.loads(markets.read_text()))
    by_coin = torch.zeros(n).index_add_(0, s.coin, s.total) / torch.bincount(s.coin, minlength=n)
    return name, kind, s.mean, s.error, by_coin.tolist()


def _attack_one(job) -> dict:
    label, name, folder, kind, seed, sizes = job
    torch.set_num_threads(1)
    victim = _maker(name, folder)
    if kind == "rule":
        a = search_rule(victim, seed, sizes.rounds)
    else:
        a = search_network(victim, seed, kind == "honest network", sizes.episodes)
    row = {"victim": label, "attacker": kind, "seed": seed, "score": a.victim_score, "error": a.error}
    row |= {"attacker_profit": a.profit, "games_searched": a.games_played}
    print(json.dumps(row), flush=True)
    return row


def sit(folder: Path, kinds: Sequence[str], markets: Path, seed: int, sizes=Sizes(), workers=5) -> dict:
    """Both parts of the exam, for agents saved as base_N.pt and final_N.pt."""
    finals = sorted(f.stem for f in folder.glob("final_*.pt"))
    bases = [f.replace("final", "base") for f in finals]
    versions = {f: list(formulas(f)) for f in SPECS}
    names = [*finals, *bases, "hardened_rule_0", *(v for group in versions.values() for v in group)]
    jobs = [(n, folder, k, sizes.games, seed + i, markets) for n in names for i, k in enumerate(kinds)]
    scores, errors, coins = ({n: {} for n in names} for _ in range(3))
    with ProcessPoolExecutor(workers) as pool:
        for name, kind, mean, error, by_coin in pool.map(_play_one, jobs):
            scores[name][kind], errors[name][kind], coins[name][kind] = mean, error, by_coin
    result = verdict([scores[n] for n in finals], [scores[n] for n in versions["rule"]])
    average = lambda n: float(np.mean(list(scores[n].values())))
    best = {f: max(v, key=average) for f, v in versions.items()}
    of_coin = lambda group: np.mean([[coins[n][k] for k in kinds] for n in group], (0, 1))
    ahead = float((of_coin(finals) > of_coin([best["rule"]])).mean())
    main = {
        "scores": scores,
        "errors": errors,
        "best_versions": best,
        "coins_ahead": ahead,
        "verdict": result,
    }

    attacked = finals[: sizes.victims]
    jobs = [(v, v, folder, k, s, sizes) for v in attacked for k, s in sizes.searches]
    jobs += [
        (v, v, folder, k, s, sizes) for v in (best["rule"], "hardened_rule_0") for k, s in sizes.searches
    ]
    with ProcessPoolExecutor(min(8, 2 * workers)) as pool:
        rows = list(pool.map(_attack_one, jobs))
    worst = [[r["score"] for r in rows if r["victim"] == v] for v in attacked]
    judged = attack_verdict(worst, [average(n) for n in bases], [average(n) for n in finals])
    return {"main": main, "attack": {"searches": rows, "verdict": judged}}


def main(command: str) -> None:
    show = lambda out: print(json.dumps({p: out[p]["verdict"] for p in ("main", "attack")}, indent=1))
    match command:
        case "lock-code" | "lock-agents":
            lock(ROOT, command.removeprefix("lock-"))
        case "rehearse":
            small = Sizes(games=3000, searches=SEARCHES[::2], victims=2, rounds=2, episodes=30)
            show(sit(ROOT / "data/agents/rehearsal", DEVELOPMENT, MARKETS, seed=4_000_000_000, sizes=small))
        case "open":
            from skew.hidden import HIDDEN

            path = start(ROOT)
            out = sit(ROOT / "agents", tuple(HIDDEN), TEST_MARKETS, seed=6_000_000_000)
            path.write_text(json.dumps(json.loads(path.read_text()) | out, indent=1) + "\n")
            show(out)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "")
