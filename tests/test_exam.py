import json
from datetime import date

import pytest
import torch

from skew import exam
from skew.agent import Agent, save
from skew.attack import fixed_attack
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
    for folder, name in (("src/skew", "sim.py"), ("configs", "rules.json"), (exam.AGENTS, "final_1.pt")):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / name).write_text("one")
    return tmp_path


def test_lock_catches_any_change(project):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    exam.verify(project)
    for name in ("src/skew/sim.py", "configs/rules.json", f"{exam.AGENTS}/final_1.pt"):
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


def test_a_crashed_attempt_can_resume_but_a_finished_one_cannot(project):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    path = exam.start(project)
    opened = path.read_text()
    assert exam.start(project).read_text() == opened
    path.write_text(json.dumps(json.loads(opened) | {"main": {}}))
    with pytest.raises(FileExistsError):
        exam.start(project)


def test_another_torch_version_is_a_change(project, monkeypatch):
    exam.lock(project, "code")
    exam.lock(project, "agents")
    monkeypatch.setattr(exam, "VERSIONS", exam.VERSIONS | {"torch": "0.1"})
    with pytest.raises(exam.Changed, match="torch"):
        exam.verify(project)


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


def test_missing_or_wrong_pieces_are_noticed_before_the_attempt(tmp_path):
    with pytest.raises(exam.Changed):
        exam.check_markets(tmp_path / "none.json")
    with pytest.raises(exam.Changed):
        exam.check_markets(exam.MARKETS)  # training coins
    for s in (1, 2):
        save(Agent(seed=s), tmp_path / f"base_{s}.pt")
        save(Agent(seed=s + 10), tmp_path / f"final_{s}.pt")
    exam.check_agents(tmp_path, ("static",), exam.MARKETS, pairs=2)
    with pytest.raises(exam.Changed, match="pairs"):
        exam.check_agents(tmp_path, ("static",), exam.MARKETS)
    save(Agent(seed=1), tmp_path / "final_2.pt")
    with pytest.raises(exam.Changed, match="identical"):
        exam.check_agents(tmp_path, ("static",), exam.MARKETS, pairs=2)


def test_bad_numbers_never_pass():
    with pytest.raises(ValueError):
        exam.attack_verdict([[1.0, float("nan")]], [15.0], [15.0])
    assert exam.attack_verdict([[1.0, None]], [15.0], [15.0])["passed"]
    losing = exam.verdict(table(*[[-3] * 8] * 5), table([-1] * 8))
    assert losing["lead"] > 0 and not losing["passed"]


def different(seed, wider):
    a = Agent(seed=seed)
    with torch.no_grad():
        a.out.bias.view(-1, 5)[:, :2] = 2 * wider  # each agent quotes at its own distance
    return a


def test_the_whole_exam_on_a_small_scale(tmp_path):
    """Every number in the report must belong to the maker, rival type and coins it is filed under."""
    agents = {f"{k}_{s}": different(s, w) for k, s, w in
              (("base", 1, 0.0), ("base", 2, 0.1), ("final", 1, 0.3), ("final", 2, 0.5))}  # fmt: skip
    for name, a in agents.items():
        save(a, tmp_path / f"{name}.pt")
    few = tmp_path / "markets.json"  # not the usual coins
    all_coins = json.loads(exam.MARKETS.read_text())
    few.write_text(json.dumps({c: all_coins[c] for c in list(all_coins)[5:8]}))
    small = exam.Sizes(games=60, searches=(("give away", 0),), victims=2)
    kinds, journal = ("static", "match"), tmp_path / "jobs.jsonl"
    out = exam.sit(tmp_path, kinds, few, 1, journal, small, workers=2)
    average = {}
    for name, a in agents.items():
        direct = [exam._score(a.maker(), (k,), 60, 1 + i, few).mean for i, k in enumerate(kinds)]
        row = out["main"]["table"][name]
        assert [row[k]["mean"] for k in kinds] == pytest.approx(direct, rel=1e-4)
        assert set(row["static"]["by_coin"]) == set(list(all_coins)[5:8])
        average[name] = sum(direct) / 2
    lost = max(1 - average[f"final_{s}"] / average[f"base_{s}"] for s in (1, 2))
    assert out["attack"]["verdict"]["most_lost"] == pytest.approx(lost, rel=1e-3)
    for row in out["attack"]["searches"][:2]:
        assert row["score"] == pytest.approx(
            fixed_attack(agents[row["victim"]].maker, few).victim_score, rel=1e-3
        )
    assert len({r["score"] for r in out["attack"]["searches"][:2]}) == 2
    own = [r["score"] for r in out["attack"]["searches"] if r["victim"].startswith("final_")]
    assert out["attack"]["verdict"]["worst"] == pytest.approx(min(own), abs=1e-6)

    # picked up again after a crash: finished jobs are not repeated, missing ones are
    lines = journal.read_text().splitlines()
    journal.write_text("\n".join(lines[:-3]) + "\n")
    assert exam.sit(tmp_path, kinds, few, 1, journal, small, workers=2) == out
    assert sorted(journal.read_text().splitlines()) == sorted(lines)


def test_earlier_versions_compete_under_their_own_formula(tmp_path, monkeypatch):
    rules = json.loads((exam.CONFIGS / "rules.json").read_text())
    first = rules["gated"][0]
    small = {f: rules[f][:1] for f in (*exam.SPECS, "hardened_gated")}
    small["earlier_gated"] = [first | {"settings": [x + 0.1 for x in first["settings"]]}]
    (tmp_path / "rules.json").write_text(json.dumps(small))
    monkeypatch.setattr(exam, "CONFIGS", tmp_path)
    tuned = exam.versions()
    assert tuned["gated"] == ["gated_0", "earlier_gated_0"] and tuned["glft"] == ["glft_0"]
    v = exam.Market(50, ("static",), seed=1).view()
    new, old = (exam._maker(n, tmp_path)()(v).ask for n in tuned["gated"])
    assert not torch.equal(new, old)
