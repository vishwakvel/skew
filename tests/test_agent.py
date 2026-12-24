import dataclasses

import torch

from skew.agent import Agent, load, save
from skew.sim import Market
from skew.rivals import TRAINING
from tests.test_sim import RULE


def views(games=64, steps=6):
    m = Market(games, TRAINING, seed=3, rival_rule=RULE)
    maker, seen = Agent(seed=0).maker(), []
    with torch.no_grad():
        for _ in range(steps):
            v = m.view()
            seen.append(v)
            m.step(maker(v))
    return seen


def play_back(agent, seen):
    maker = agent.maker()
    with torch.no_grad():
        return [torch.stack(dataclasses.astuple(maker(v)), 1) for v in seen]


def strong(**kw):
    """An untrained agent with its last layer blown up, so that inputs visibly matter."""
    a = Agent(seed=1, **kw)
    with torch.no_grad():
        a.out.weight.mul_(20)
    return a


def test_starts_as_a_plain_spread_leaning_against_inventory():
    q = play_back(Agent(seed=0), views())
    assert all(((x[:, :2] > 0) & (x[:, :2] < 1.6)).all() for x in q)
    v = dataclasses.replace(views()[0], inv=torch.full((64,), 4.0))
    long = play_back(Agent(seed=0), [v])[0]
    assert (long[:, 0] < long[:, 1]).all()


def test_games_do_not_leak_into_each_other():
    seen, a = views(), strong()
    other = [dataclasses.replace(v, best=torch.cat([v.best[:1] + 0.5, v.best[1:]])) for v in seen]
    x, y = play_back(a, seen), play_back(a, other)
    assert all(torch.allclose(p[1:], q[1:], atol=1e-5) for p, q in zip(x, y))
    assert not torch.allclose(x[0][0], y[0][0])


def test_memory_matters_and_resets():
    seen, a = views(), strong()
    assert all(torch.equal(p, q) for p, q in zip(play_back(a, seen), play_back(a, seen)))
    assert not torch.allclose(play_back(a, seen)[-1], play_back(a, seen[-1:])[0])
    b = strong(memory=False)
    assert torch.allclose(play_back(b, seen)[-1], play_back(b, seen[-1:])[0])


def test_inventory_never_enters_memory():
    """Plan 4 evaluates every inventory level on one pass, which needs this."""
    seen, a = views(), strong()
    moved = [dataclasses.replace(v, inv=-v.inv) for v in seen[:-1]] + seen[-1:]
    assert torch.equal(play_back(a, seen)[-1], play_back(a, moved)[-1])


def test_linear_agent_is_linear():
    a = strong(hidden=False)
    x = torch.randn(3, 9, a.inputs)
    f = lambda z: a(z, None)[0]
    assert torch.allclose(f(x[0] + x[1]) - f(x[1]), f(x[0]) - f(0 * x[0]), atol=1e-4)


def test_saved_agent_reloads_exactly(tmp_path):
    a = strong(memory=False)
    save(a, tmp_path / "a.pt")
    b = load(tmp_path / "a.pt")
    assert all(torch.equal(p, q) for p, q in zip(play_back(a, views()), play_back(b, views())))
