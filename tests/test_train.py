import itertools
import math

import pytest
import torch
from torch import nn

import skew.train as train
from skew.agent import Agent, save
from skew.sim import Market
from skew.train import Plan
from tests.test_sim import RULE


class NoValue(nn.Module):
    def forward(self, x):
        return torch.zeros(*x.shape[:-1], 1)


QUOTES, SWITCHES = [1.0, 1.0, 0, 0, 0], [0, 0, 1.0, 1.0, 1.0]


def brute_force(agent, kinds, seeds, what=QUOTES, games=40_000, steps=12, h=0.04):
    """Move our answers by h both ways on the same games, and measure what happens."""
    slopes = []
    for seed in seeds:
        ends = []
        for way in (1, -1):
            moved = Agent(seed=0)
            moved.load_state_dict(agent.state_dict())
            moved.start += way * h * torch.tensor(what)
            m = Market(games, kinds, seed=seed, rival_rule=RULE)
            plan = Plan(chunk=steps)
            with torch.no_grad():
                r = train.rollout(moved, NoValue(), m, None, plan)
            ends.append(r.rewards.sum(0) * train.REWARD_UNIT)
        slopes.append((ends[0] - ends[1]) / (2 * h))
    x = torch.cat(slopes)
    return x.mean().item(), (x.std() / len(x) ** 0.5).item()


def from_trainer(agent, kinds, seeds, what=QUOTES, games=40_000, steps=12):
    got = []
    for seed in seeds:
        shift = torch.zeros((), requires_grad=True)
        start = agent.start.clone()
        agent.start = start + shift * torch.tensor(what)
        m = Market(games, kinds, seed=seed, rival_rule=RULE)
        plan = Plan(chunk=steps)
        r = train.rollout(agent, NoValue(), m, None, plan)
        adv = train.advantages(r.rewards.detach(), r.values, 1.0, 1.0)
        (g,) = torch.autograd.grad(train.objective(r.rewards, r.logps, adv), shift)
        got.append(g.item() * steps * train.REWARD_UNIT)
        agent.start = start
    x = torch.tensor(got)
    return x.mean().item(), (x.std() / len(x) ** 0.5).item()


@pytest.mark.parametrize(
    "kinds, what, h",
    [
        (("static",), QUOTES, 0.04),
        (("static",), SWITCHES, 0.3),
        (("match", "volume"), QUOTES, 0.04),
    ],
)
def test_gradient_matches_brute_force(kinds, what, h):
    agent = Agent(seed=0)
    true, e1 = brute_force(agent, kinds, range(4), what, h=h)
    ours, e2 = from_trainer(agent, kinds, range(10, 18), what)
    assert abs(true - ours) < 4 * math.hypot(e1, e2) + 0.02 * abs(true), (true, e1, ours, e2)


def test_advantages_by_hand():
    r, v = torch.tensor([[1.0], [2.0]]), torch.tensor([[0.5], [1.0], [4.0]])
    # last: 2 + .5*4 - 1 = 3; first: 1 + .5*1 - .5 + .5*.5*3 = 1.75
    assert train.advantages(r, v, 0.5, 0.5).flatten().tolist() == [1.75, 3.0]


SMALL = dict(games=32, steps=20, chunk=10, episodes=6, checks=6, critic_first=1)


def test_collapse_goes_back_to_the_best_version(monkeypatch, tmp_path):
    seen, scores = [], iter([10.0, 11.0, 2.0, 10.9, 10.8, 10.7])
    monkeypatch.setattr(
        train, "check", lambda a, *_: (seen.append(a.out.bias.detach().clone()), next(scores))[1]
    )
    a = train.train(Plan(seed=1, **SMALL), tmp_path / "a.pt")
    assert torch.equal(a.out.bias, seen[1])  # the 11.0 version is returned
    assert "went back" in (tmp_path / "a.jsonl").read_text()


def test_three_collapses_stop_training(monkeypatch, tmp_path):
    scores = iter([10.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(train, "check", lambda *_: next(scores))
    with pytest.raises(train.Diverged):
        train.train(Plan(seed=1, **SMALL), tmp_path / "a.pt")


def test_same_seed_same_agent(monkeypatch, tmp_path):
    rising = itertools.count()
    monkeypatch.setattr(train, "check", lambda *_: next(rising))  # so the last version is kept
    a, b = (train.train(Plan(seed=5, **SMALL), tmp_path / f"{k}.pt") for k in "ab")
    assert torch.equal(a.out.weight, b.out.weight)
    assert not torch.equal(a.out.weight, Agent(seed=5).out.weight)


def test_real_cash_matches_the_score():
    n, a = 40_000, Agent(seed=0)
    m, maker, total = Market(n, ("static", "match", "generated"), seed=2), a.maker(), 0.0
    with torch.no_grad():
        for _ in range(60):
            total = total + m.step(maker(m.view()))
    gap = m.realised() - total
    assert abs(gap.mean()) < 3.5 * gap.std() / n**0.5


def test_population_keeps_the_most_harmful():
    p = train.Population(torch.Generator().manual_seed(0), size=8)
    p.harm, p.met = torch.arange(8.0), torch.ones(8)
    worst = p.rows[[7, 6]].clone()
    p.evolve()
    assert torch.equal(p.rows[:2], worst)
    assert not (p.rows[2:, None] == worst).all(-1).any() and p.met.sum() == 0


def test_known_attackers_never_leave_the_population():
    known = torch.arange(24.0).view(2, 12)
    p = train.Population(torch.Generator().manual_seed(0), size=8, known=known)
    assert len(p.rows) == 8 and torch.equal(p.rows[:2], known)
    p.harm, p.met = torch.arange(8.0), torch.ones(8)  # the known ones did the least harm
    worst = p.rows[7].clone()
    p.evolve()
    assert len(p.rows) == 8 and torch.equal(p.rows[:2], known) and torch.equal(p.rows[2], worst)


def test_population_remembers_who_did_the_harm():
    p, m = train.Population(torch.Generator().manual_seed(0), size=4), Market(100, ("static",), seed=1)
    p.join(m, 0.5)
    p.record(m, torch.where(p.who == 2, -30.0, 10.0))
    worst = p.rows[2].clone()
    p.evolve()
    assert torch.equal(p.rows[0], worst)


def test_attack_training_seats_attackers_and_starts_from_a_saved_agent(monkeypatch, tmp_path):
    seated, real = [], Market.seat_guest
    monkeypatch.setattr(
        Market, "seat_guest", lambda m, g, w: (seated.append(w.float().mean().item()), real(m, g, w))
    )
    monkeypatch.setattr(train, "check", lambda *_: 1.0)
    first = train.train(Plan(seed=1, **SMALL), tmp_path / "first.pt")
    plan = Plan(seed=2, attack_share=0.5, begin=str(tmp_path / "first.pt"), **(SMALL | {"critic_first": 6}))
    second = train.train(plan, tmp_path / "second.pt")
    assert seated == [0.5] * 6
    assert torch.equal(first.out.weight, second.out.weight)  # only the critic has learned so far


def test_attack_training_keeps_the_latest_sound_version(monkeypatch, tmp_path):
    """Its normal score may slip a little: the point is what it learned about attackers."""
    train.train(Plan(seed=1, **SMALL), tmp_path / "first.pt")
    seen, scores = [], iter([9.0, 10.0, 11.0, 10.9, 10.8, 10.7, 10.0])  # the last costs over 5%
    monkeypatch.setattr(
        train, "check", lambda a, *_: (seen.append(a.out.bias.detach().clone()), next(scores))[1]
    )
    plan = Plan(seed=2, attack_share=0.5, begin=str(tmp_path / "first.pt"), **SMALL)
    assert torch.equal(train.train(plan, tmp_path / "second.pt").out.bias, seen[5])


def test_the_recipe_trains_the_base_first_and_then_hardens_it(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(train, "train", lambda plan, path: seen.append((plan, path)))
    train.follow_recipe(11, tmp_path)
    (base, base_path), (final, final_path) = seen
    assert base_path == tmp_path / "base_11.pt" and final_path == tmp_path / "final_11.pt"
    assert base.attack_share == 0 and base.begin is None
    assert final.attack_share > 0 and final.begin == str(base_path)
    assert len(final.networks) == 8 and not base.networks
    assert base.hard == final.hard == train.HARD
    assert base.seed != final.seed and base.rivals == final.rivals == train.POOL


def test_networks_play_their_own_games_and_the_rest_are_unchanged():
    nets = [Agent(seed=s) for s in (1, 2)]
    with torch.no_grad():
        for k, n in enumerate(nets):
            n.out.weight.zero_()  # a constant price, different for each
            n.out.bias.view(-1, 5)[:, :2] += k
    n = [x.requires_grad_(False) for x in nets]
    make = lambda networks: train.Population(torch.Generator().manual_seed(0), 4, networks)
    quotes = {}
    for name, networks in (("none", []), ("two", n)):
        m = Market(100, ("static",), seed=1)
        p = make(networks)
        p.join(m, 0.4)
        assert m.guest_seat.sum() == 40
        quotes[name] = m.guest(m.view(1)).ask
    assert p.evolving == 20
    alone = [x.maker()(Market(100, ("static",), seed=1).view(1)).ask for x in n]
    torch.testing.assert_close(quotes["two"][20:30], alone[0][20:30])
    torch.testing.assert_close(quotes["two"][30:40], alone[1][30:40])
    assert torch.equal(quotes["two"][:20], quotes["none"][:20])
    assert torch.equal(quotes["two"][40:], quotes["none"][40:])
    p.record(m, torch.where(torch.arange(100) < 20, 1.0, -99.0))
    assert p.met.sum() == 20 and p.harm.sum() == -20  # networks' games are not blamed on the settings


def test_training_against_saved_networks_runs_across_chunks(tmp_path):
    save(Agent(seed=5), tmp_path / "net.pt")
    plan = Plan(seed=2, attack_share=0.5, networks=(str(tmp_path / "net.pt"),), **SMALL)
    assert torch.isfinite(train.train(plan, tmp_path / "a.pt").out.weight).all()


def test_attack_training_may_not_cost_more_than_its_limit_from_the_start(monkeypatch, tmp_path):
    first = train.train(Plan(seed=1, **SMALL), tmp_path / "first.pt")
    scores = iter([20.0, 17.0, 17.0, 16.5, 16.5, 16.2, 16.2])  # all sound, all over 5% below 20
    monkeypatch.setattr(train, "check", lambda *_: next(scores))
    plan = Plan(seed=2, attack_share=0.5, begin=str(tmp_path / "first.pt"), **(SMALL | {"critic_first": 0}))
    assert torch.equal(train.train(plan, tmp_path / "second.pt").out.bias, first.out.bias)
