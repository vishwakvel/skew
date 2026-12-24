"""The simulator exam: rules fixed beforehand, opened once.

python -m skew.exam lock-code     before the final training
python -m skew.exam lock-agents   after it
python -m skew.exam open          refuses if anything changed or it was opened before
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from skew.baselines import SPECS, Maker
from skew.data import CONFIGS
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
    build = SPECS[name].build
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
