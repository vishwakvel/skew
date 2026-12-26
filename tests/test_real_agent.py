import json

import numpy as np
import pytest
import torch

import skew.train as training
from skew import real_agent as ra
from skew import replay as fast
from skew.agent import INPUTS, Agent, load, market_inputs, save
from skew.sim import Market, play
from skew.train import Diverged, Plan, train
from skew.windows import EXTRA, NAMES
from tests.test_real_rules import batch

SMALL = dict(episodes=4, games=64, steps=80, critic_first=1, checks=2)


@pytest.fixture
def practice(monkeypatch):
    """Training on a handful of made-up recorded windows."""
    made = lambda gen: ra.Practice([batch(6)], [batch(4, seed=1)], gen, windows=8)
    monkeypatch.setattr(ra.Practice, "from_disk", classmethod(lambda cls, gen, plan: made(gen)))
    return made


def test_old_agents_still_load_and_play_the_same(tmp_path):
    old = load(training.CONFIGS.parent / "agents/final_21.pt")
    assert old.inputs == INPUTS and not old.config["real"]
    score = play(old.maker(), 200, training.POOL, seed=5, steps=60, rival_rule=training.rival_rule())
    assert score.sum().item() == pytest.approx(793.633, rel=1e-5)  # from before real markets


def test_simulator_part_of_a_new_agent_sees_blanks():
    new = Agent(0, real=True)
    x = torch.randn(3, INPUTS)
    padded = torch.cat([x, torch.zeros(3, len(EXTRA) + 2)], 1)
    torch.testing.assert_close(new(x, None)[0], new(padded, None)[0])
    assert play(new.maker(), 8, training.POOL[:2], seed=0, steps=5).isfinite().all()


def test_shared_inputs_mean_the_same_in_both_arenas():
    m = Market(5, training.POOL[:3], seed=1)
    for _ in range(4):
        m.step(Agent(0).maker()(m.view()))
    v, b = m.view(), batch(1)
    seen = torch.zeros(1, 5, len(NAMES))
    pairs = torch.cat([v.best, v.best_fast, v.best_slow], 1)
    seen[0, :, :6] = pairs
    for k, name in enumerate(NAMES[6:16], 6):
        seen[0, :, k] = getattr(v, name)
    b.seen = seen
    x = ra.real_inputs(b, torch.zeros(1))
    torch.testing.assert_close(x[0, :, :INPUTS], market_inputs(v))
    assert (x[..., -1] == 1).all()  # says which arena


def test_agent_never_sees_beyond_the_present():
    b, agent = batch(2), Agent(0, real=True)
    bonus = torch.tensor([1.0, 3.0])
    before = ra.tables(agent, ra.real_inputs(b, bonus))
    b.seen[:, 200:] = 9
    after = ra.tables(agent, ra.real_inputs(b, bonus))
    assert torch.equal(before[:, :200], after[:, :200]) and not torch.equal(before[:, 200:], after[:, 200:])


def test_real_gradient_matches_brute_force():
    b, bonus = fast.part(batch(2), slice(None), slice(0, 40)), torch.tensor([1.0, 3.0])
    agent = Agent(3, real=True).double()
    b.seen = b.seen.double()
    loss = lambda: ra.expected(agent, b, bonus.double(), warm=10)
    g = torch.autograd.grad(loss(), list(agent.parameters()))
    for p, slope in zip(agent.parameters(), g):
        i = slope.abs().argmax()
        with torch.no_grad():
            p.view(-1)[i] += 1e-4
            up = loss().item()
            p.view(-1)[i] -= 2e-4
            down = loss().item()
            p.view(-1)[i] += 1e-4
        assert slope.view(-1)[i].item() == pytest.approx((up - down) / 2e-4, rel=0.03)


def test_real_practice_improves_the_score(practice):
    gen = torch.Generator().manual_seed(0)
    school, agent = practice(gen), Agent(0, real=True)
    opt = torch.optim.Adam(agent.parameters(), 3e-3)
    before = school.check(agent)
    for _ in range(60):
        school.step(agent, opt)
    assert school.check(agent) > before + 1


def test_one_bot_trains_in_both_and_saves(practice, tmp_path):
    agent = train(Plan(real=True, **SMALL), tmp_path / "one.pt")
    again = load(tmp_path / "one.pt")
    assert again.config["real"] and all(map(torch.equal, agent.parameters(), again.parameters()))
    rows = [json.loads(x) for x in open(tmp_path / "one.jsonl")]
    assert all({"score", "real"} <= set(r) for r in rows if "episode" in r)


def test_real_only_never_touches_the_simulator(practice, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "Market", lambda *a, **k: pytest.fail("used the simulator"))
    train(Plan(real=True, sim=False, **SMALL), tmp_path / "r.pt")


@pytest.mark.parametrize("broken", ["sim", "real"])
def test_collapse_in_either_arena_rolls_back(practice, tmp_path, monkeypatch, broken):
    scores = {"sim": iter([5.0, 5.0, 5.0, 5.0]), "real": iter([5.0, 5.0, 5.0, 5.0])}
    scores[broken] = iter([5.0, -40.0, float("nan"), -40.0])
    monkeypatch.setattr(training, "check", lambda *a: next(scores["sim"]))
    monkeypatch.setattr(ra.Practice, "check", lambda *a: next(scores["real"]))
    with pytest.raises(Diverged):
        train(Plan(real=True, **SMALL | {"checks": 4}), tmp_path / "x.pt")
    rows = [json.loads(x) for x in open(tmp_path / "x.jsonl")]
    assert sum("went_back_to" in r for r in rows) == 3


def test_checkpoint_of_a_new_agent_round_trips(tmp_path):
    a = Agent(5, real=True, size=16)
    save(a, tmp_path / "a.pt")
    b = load(tmp_path / "a.pt")
    x = torch.randn(2, a.inputs)
    assert torch.equal(a(x, None)[0], b(x, None)[0]) and np.isclose(b.inputs, INPUTS + len(EXTRA) + 2)


@pytest.mark.parametrize(
    "group, names", [("book", ["imbalance"]), ("bitcoin", ["btc_1", "btc_5", "btc_30", "btc_300"])]
)
def test_a_blind_agent_ignores_exactly_its_group(group, names, practice, tmp_path):
    train(Plan(sim=False, real=True, blind=(group,), **SMALL), tmp_path / "a.pt")
    agent = load(tmp_path / "a.pt")
    b = batch(2)
    x = ra.real_inputs(b, torch.tensor([1.0, 3.0]))
    before = ra.tables(agent, x)
    for k, name in enumerate(EXTRA):
        b.seen[..., NAMES.index(name)] += 0.37
        changed = not torch.equal(ra.real_inputs(b, torch.tensor([1.0, 3.0])), x)
        assert changed
        same = torch.equal(ra.tables(agent, ra.real_inputs(b, torch.tensor([1.0, 3.0]))), before)
        assert same == (name in names), name
        b.seen[..., NAMES.index(name)] -= 0.37
        b.seen = batch(2).seen
