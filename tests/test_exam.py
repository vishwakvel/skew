import json
from datetime import date

import pytest
import torch

from skew import exam
from skew.agent import Agent, save
from skew.data import check_access

KINDS = [f"k{i}" for i in range(8)]


def table(*rows):
    return [dict(zip(KINDS, map(float, r))) for r in rows]


def test_a_clear_win_passes():
    rules = table([10] * 8, [9] * 8)
    v = exam.verdict(table(*[[12 + 0.1 * s] * 8 for s in range(5)]), rules)
    assert v["passed"] and v["lead"] == pytest.approx(0.22) and v["kinds_won"] == 8


def test_the_best_rule_version_is_the_opponent():
    v = exam.verdict(table(*[[12] * 8] * 5), table([5] * 8, [11.5] * 8))
    assert v["rule_version"] == 1 and v["lead"] == pytest.approx(12 / 11.5 - 1) and not v["passed"]


def test_one_lucky_rival_is_not_enough():
    v = exam.verdict(table(*[[10.2] * 7 + [40]] * 5), table([10] * 8))
    assert v["lead"] > 0.1 and v["lead_without_best_kind"] == pytest.approx(0.02) and not v["passed"]


def test_one_losing_seed_fails():
    v = exam.verdict(table(*[[14] * 8] * 4, [9.9] * 8), table([10] * 8))
    assert v["lead"] > 0.1 and not v["checks"]["every seed ahead"] and not v["passed"]


def test_winning_five_kinds_fails():
    v = exam.verdict(table(*[[16] * 5 + [9.9] * 3] * 5), table([10] * 8))
    assert v["kinds_won"] == 5 and not v["passed"]


def test_attack_verdict():
    before, after = [15.0, 15.0], [14.5, 14.4]
    assert exam.attack_verdict([[0.5, 3.0], [0.1, 2.0]], before, after)["passed"]
    assert not exam.attack_verdict([[0.5, 3.0], [-0.1, 2.0]], before, after)["passed"]
    assert not exam.attack_verdict([[0.5, 3.0], [0.1, 2.0]], before, [14.5, 14.0])["passed"]


@pytest.fixture
def project(tmp_path):
    for folder, name in (("src/skew", "sim.py"), ("configs", "rules.json"), ("agents", "final_1.pt")):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / name).write_text("one")
    return tmp_path


def test_lock_catches_any_change(project):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    exam.verify(project)
    for name in ("src/skew/sim.py", "configs/rules.json", "agents/final_1.pt"):
        (project / name).write_text("two")
        with pytest.raises(exam.Changed, match=name.split("/")[-1]):
            exam.verify(project)
        (project / name).write_text("one")
    (project / "src/skew/extra.py").write_text("new")
    with pytest.raises(exam.Changed, match="extra.py"):
        exam.verify(project)


def test_order_is_enforced(project):
    with pytest.raises(exam.Changed):
        exam.lock(project, "agents")
    exam.lock(project, "code")
    with pytest.raises(exam.Changed):
        exam.verify(project)  # agents are not locked yet
    with pytest.raises(FileExistsError):
        exam.lock(project, "code")
    (project / "configs/rules.json").write_text("two")
    with pytest.raises(exam.Changed):
        exam.lock(project, "agents")


def test_opens_only_once(project):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    exam.start(project)
    with pytest.raises(FileExistsError):
        exam.start(project)


def test_locking_does_not_unlock_live_recordings(project):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    coin = json.loads((exam.CONFIGS / "coins.json").read_text())["held_out"][0]
    with pytest.raises(PermissionError):
        check_access(coin, date(2026, 12, 25), "simulator exam", project)


def test_makers_meet_identical_games():
    scores = exam.by_kind({"a": Agent(seed=0).maker, "b": Agent(seed=0).maker}, ["static", "match"], 400, 5)
    assert torch.equal(scores["a"]["static"].total, scores["b"]["static"].total)
    assert torch.equal(scores["a"]["match"].coin, scores["b"]["match"].coin)
    assert len(scores["a"]["match"].coin.unique()) > 30


def test_a_small_rehearsal_runs_end_to_end(tmp_path):
    for kind in ("base", "final"):
        for s in (1, 2):
            save(Agent(seed=s), tmp_path / f"{kind}_{s}.pt")
    small = exam.Sizes(games=60, searches=(("rule", 1),), victims=1, rounds=1, episodes=1)
    out = exam.sit(tmp_path, ("static", "match", "shy"), exam.MARKETS, seed=1, sizes=small, workers=2)
    assert set(out["main"]["scores"]) >= {
        "final_1",
        "final_2",
        "base_1",
        "rule_0",
        "glft_0",
        "as_0",
        "fixed_0",
    }
    assert set(out["main"]["scores"]["final_1"]) == {"static", "match", "shy"}
    assert len(out["main"]["verdict"]["lead_by_seed"]) == 2
    assert [a["victim"] for a in out["attack"]["searches"]] == [
        "final_1",
        out["main"]["best_versions"]["rule"],
        "hardened_rule_0",
    ]
    json.dumps(out)
