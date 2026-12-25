import dataclasses
import json

import pytest
import torch

from skew.rivals import TRAINING
from skew.sim import Market, play
from skew.views import ALWAYS, CAP, NEVER, Quote

RULE = torch.tensor([0.1, 0.7, 0.1, 0.4, 0.12, 0.3, 0.05, 0.3, 4.0, 2.0, 0.3, 9.0])


def flat(n, ask=0.5, bid=0.5, hedge=NEVER, ask_off=NEVER, bid_off=NEVER):
    return Quote(*(torch.full((n,), float(x)) for x in (ask, bid, hedge, ask_off, bid_off)))


def plain(v):
    return flat(len(v.inv))


def leaning(v):
    n = len(v.inv)
    q = flat(n, hedge=-1.0, ask_off=-1.0, bid_off=-1.0)
    return dataclasses.replace(q, ask=0.6 - 0.1 * v.inv, bid=0.6 + 0.1 * v.inv)


def wild(v):
    g = torch.Generator().manual_seed(int(v.inv.sum().item()) % 1000)
    r = torch.rand(5, len(v.inv), generator=g)
    return Quote(2 * r[0] - 0.3, 2 * r[1] - 0.3, 4 * r[2] - 2, 4 * r[3] - 2, 4 * r[4] - 2)


@pytest.fixture(scope="module")
def trending(tmp_path_factory):
    """A market where the informed side moves the price a lot, so every term is large enough to test."""
    path = tmp_path_factory.mktemp("m") / "markets.json"
    coin = {"impact": 0.4, "one_sided": 0.6, "persist": 0.95, "drift": 0.2, "vol": 1.0}
    path.write_text(json.dumps({"X": coin | {"push": 0.6, "pickoffs": [[0.2, 0.0, 1.0], [0.45, 0.7, 0.8]]}}))
    return path


@pytest.mark.parametrize("maker", [plain, leaning, wild])
def test_books_match_the_formula(maker, trending):
    """The expected reward and real cash agree, with hedges, switches and pick-offs."""
    n = 20_000
    m, total = Market(n, TRAINING, seed=1, rival_rule=RULE, markets=trending), 0.0
    for _ in range(100):
        total = total + m.step(maker(m.view()))
    gap = m.realised() - total
    assert abs(gap.mean()) < 3 * gap.std() / n**0.5
    assert abs(total.mean()) > 5 * gap.std() / n**0.5  # so the check has something to see


def test_an_off_side_never_trades():
    m = Market(4000, ("static",), seed=2, skill=1.0)
    for _ in range(100):
        m.step(flat(4000, ask=-1, ask_off=ALWAYS))
        assert (m.view().won <= 0).all()
    assert (m.view().inv > 0).any() and (m.view().inv >= 0).all()


def test_gradient_matches_finite_differences():
    torch.set_default_dtype(torch.float64)
    try:

        def reward(ask, bid):
            m = Market(200, ("static", "undercut"), seed=3)
            m.step(flat(200, 0.4, 0.4))
            q = flat(200)
            return m.step(dataclasses.replace(q, ask=ask, bid=bid))

        ask, bid = torch.linspace(0.1, 1.5, 200), torch.linspace(1.4, 0.2, 200)
        for k in (0, 1):
            x = [ask.clone().requires_grad_(), bid.clone().requires_grad_()]
            (g,) = torch.autograd.grad(reward(*x).sum(), x[k])
            up, down, h = [ask.clone(), bid.clone()], [ask.clone(), bid.clone()], 1e-5
            up[k] += h
            down[k] -= h
            numeric = (reward(*up) - reward(*down)) / (2 * h)
            torch.testing.assert_close(g, numeric, rtol=1e-3, atol=1e-7)
    finally:
        torch.set_default_dtype(torch.float32)


def test_same_seed_same_game():
    a, b, c = (play(plain, 500, TRAINING, seed=s, steps=60, rival_rule=RULE) for s in (5, 5, 6))
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_global_random_state_is_untouched():
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    play(plain, 50, ("static",), seed=1, steps=5)
    assert torch.equal(a, torch.rand(3))


def test_empty_slots_win_nothing_and_are_not_the_best_price():
    m = Market(3000, ("static",), seed=7, n_rivals=1)
    for _ in range(50):
        m.step(flat(3000))
        everyone = m.view(slice(1, None))
        assert (everyone.won[:, 1:] == 0).all() and (everyone.inv[:, 1:] == 0).all()
    # with one rival, the best other price is exactly that rival's price
    torch.testing.assert_close(m.view().best, everyone.mine[:, 0].clamp(max=1.5))


def test_inventory_never_passes_the_cap():
    m = Market(3000, TRAINING, seed=8, rival_rule=RULE, skill=1.0)
    for _ in range(200):
        m.step(flat(3000, ask=2.0, bid=-0.5))
        assert m.view().inv.abs().max() <= CAP
        assert m.view(slice(1, None)).inv.abs().max() <= CAP
    assert m.view().inv.max() == CAP


def test_nan_quote_stops():
    m = Market(10, ("static",), seed=1)
    with pytest.raises(ValueError):
        m.step(flat(10, ask=float("nan")))


def test_extreme_quotes_are_clamped():
    a, b = (play(lambda v, x=x: flat(500, *x), 500, ("static",), 4, steps=30) for x in ((-100, 100), (-1, 4)))
    assert torch.equal(a, b)


def test_view_hides_the_truth():
    m = Market(100, TRAINING, seed=9, rival_rule=RULE)
    m.step(plain(m.view()))
    before = dataclasses.asdict(m.view())
    for hidden in ("informed", "picky", "leave", "arrive", "jump_chance"):
        setattr(m, hidden, -getattr(m, hidden))
    after = dataclasses.asdict(m.view())
    assert all(torch.equal(before[k], after[k]) for k in before)


@pytest.mark.parametrize("skill", [0.0, 0.25, 1.0])
def test_pickoff_rate(skill):
    n, steps = 5000, 40
    m = Market(n, ("static",), seed=10, skill=skill)
    picked = 0
    for _ in range(steps):
        m.step(flat(n, ask=0.6, bid=0.6, hedge=ALWAYS))
        picked += m.picked.abs().sum().item()
    p = 2 * m.jump_chance * torch.exp(-(0.6 - m.jump_start).clamp(min=0) / m.jump_size)
    want, wobble = steps * p.sum().item(), (steps * (p * (1 - p)).sum().item()) ** 0.5
    assert abs(picked - want) <= 3 * wobble + 1e-9


def test_copies_play_identical_games():
    kw = dict(rival_rule=RULE, steps=80)
    a = play(leaning, 600, TRAINING, 3, copies=3, **kw).view(3, 200)
    assert torch.equal(a[0], a[1]) and torch.equal(a[0], a[2]) and a[0].std() > 0
    torch.testing.assert_close(a[0], play(leaning, 200, TRAINING, 3, **kw), atol=1e-3, rtol=1e-3)


def test_hard_games_only_have_larger_jumps():
    plain, hard = Market(4000, ("static",), seed=3), Market(4000, ("static",), seed=3, hard=0.25)
    ratio = hard.jump_size / plain.jump_size
    assert torch.allclose(hard.push, plain.push * ratio)
    assert 0.2 < (ratio > 1).float().mean() < 0.3 and ratio.min() == 1 and 3 < ratio.max() <= 3.5
    assert torch.equal(hard.jump_chance, plain.jump_chance)
