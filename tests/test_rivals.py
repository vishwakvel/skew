import pytest
import torch

from skew.rivals import DEVELOPMENT, RIVALS, TRAINING, Learner
from skew.views import View

G, R = 200, 3
RULE = torch.tensor([0.1, 0.7, 0.1, 0.4, 0.12, 0.3, 0.05, 0.3, 4.0, 2.0, 0.3, 9.0])


def rival(name, games=G, seed=0):
    r = RIVALS[name](games, R, torch.Generator().manual_seed(seed))
    r.settings = RULE
    return r


def view(games=G, **known):
    """Every rival sees 0.7 everywhere and nothing happening, unless told otherwise."""
    one = {"inv": 0, "won": 0, "share": 0.3}
    two = dict.fromkeys(("mine", "mine_slow", "best", "best_fast", "best_slow"), 0.7)
    all_see = dict.fromkeys(("last_trade", "flow_fast", "flow_slow", "ret_fast", "ret_slow"), 0)
    all_see |= {"last_move": 0, "move": 1.5, "impact": 0, "jump_size": 0.1, "last_jump": 0}
    fields = {k: torch.full((games, R), float(known.get(k, x))) for k, x in one.items()}
    fields |= {k: torch.full((games, R, 2), float(known.get(k, x))) for k, x in two.items()}
    fields |= {k: torch.full((games, 1), float(known.get(k, x))) for k, x in all_see.items()}
    return View(**fields)


NOTHING = torch.zeros(G, R)


def ask(r, v):
    return r.quote(v)[..., 0]


def test_sets_do_not_overlap():
    assert not set(TRAINING) & set(DEVELOPMENT)
    assert len(DEVELOPMENT) == 14 and len(set(TRAINING)) == 9
    assert TRAINING.count("generated") == 4


@pytest.mark.parametrize("name", [*TRAINING, *DEVELOPMENT])
def test_every_rival_quotes_sensibly(name):
    r = rival(name)
    for k in range(60):
        v = view(inv=(k % 13) - 6, best=0.3 + 0.01 * k, won=(k % 3) - 1, last_trade=1, flow_fast=0.5)
        q = r.quote(v)
        assert q.shape == (G, R, 2) and torch.isfinite(q).all()
        r.learn(v, NOTHING + 0.1)
    assert -0.3 < q.median() < 4


@pytest.mark.parametrize("name", {*TRAINING, *DEVELOPMENT} - {"match", "copycat", "panicker"})
def test_long_dealers_sell_cheaper_and_buy_dearer(name):
    a, b = (rival(name).quote(view(inv=i)) for i in (0, 3))
    assert (b[..., 0] < a[..., 0]).all() and (b[..., 1] > a[..., 1]).all()


def test_undercut_goes_below_the_best_price():
    r = rival("undercut")
    want = torch.minimum(torch.maximum(0.7 - r.edge, r.floor), r.ceiling)
    torch.testing.assert_close(ask(r, view()), want)


def test_match_moves_toward_the_best_price():
    q = ask(rival("match"), view(mine=0.7, best=0.6))
    assert (q < 0.7).all() and (q > 0.6).all()


def test_grudge_punishes_for_20_steps():
    r = rival("grudge")
    calm = ask(r, view())
    r.learn(view(best=0.5), NOTHING)
    for _ in range(20):
        assert (ask(r, view()) < calm).all()
        r.learn(view(), NOTHING)
    torch.testing.assert_close(ask(r, view()), calm)


def test_volume_cuts_its_price_when_it_wins_too_little():
    r = rival("volume")
    before = r.level.clone()
    r.learn(view(share=0), NOTHING)
    assert (r.level <= before).all() and (r.level < before).any()


def test_rule_needs_settings():
    r = rival("rule")
    r.settings = None
    with pytest.raises(ValueError):
        r.quote(view())


def test_wander_spreads_out():
    r = rival("wander", 2000)
    for _ in range(100):
        r.learn(view(2000), None)
    assert 0.15 < r.drift.std() < 0.35  # settles near 0.05 / sqrt(1 - 0.98^2) = 0.25


def test_lopsided_and_hoarder_favour_one_side_and_swap():
    for name in ("lopsided", "hoarder"):
        r = rival(name)
        q = r.quote(view())
        assert (q[..., 0] != q[..., 1]).all()
        for _ in range(100):
            r.learn(view(), NOTHING)
        assert 0.2 < (r.flip < 0).float().mean() < 0.8


def test_periodic_comes_back():
    r = rival("periodic")
    first, period = ask(r, view()), 20 + 60 * r.mix
    r.tick = r.tick + period / 2
    assert ((ask(r, view()) - first).abs() > 0.05).any()
    r.tick = r.tick + period / 2
    torch.testing.assert_close(ask(r, view()), first, atol=1e-3, rtol=0)


def test_panicker_widens_only_when_holding_more_than_one():
    r = rival("panicker")
    calm = ask(r, view(inv=1))
    torch.testing.assert_close(calm, r.floor)
    assert (r.quote(view(inv=2))[..., 1] > calm + 0.1).all()


def test_copycat_repeats_the_best_price_from_five_steps_ago():
    r = rival("copycat")
    for best in (0.5, 0.9, 0.9, 0.9, 0.9):
        r.learn(view(best=best), NOTHING)
    torch.testing.assert_close(ask(r, view()), torch.full((G, R), 0.48))


def test_sleeper_moves_only_every_12_steps():
    r, changes = rival("sleeper"), torch.zeros(G, R)
    for k in range(48):
        before = ask(r, view())
        r.learn(view(best=0.3 + 0.01 * k), NOTHING)
        changes += ask(r, view()) != before
    assert (changes == 4).all()


def test_shy_steps_back_in_one_sided_flow():
    r = rival("shy")
    assert (ask(r, view(flow_fast=0.6)) > ask(r, view(flow_fast=0.2))).all()


def test_winstay_raises_after_a_win_and_cuts_after_a_loss():
    r = rival("winstay")
    start = r.level.clone()
    r.learn(view(won=1, last_trade=1), NOTHING)
    assert (r.level > start).all()
    top = r.level.clone()
    r.learn(view(won=0, last_trade=1), NOTHING)
    assert (r.level < top).all()


def test_momentum_leans_with_the_trend():
    q = rival("momentum").quote(view(ret_fast=2))
    assert (q[..., 0] > q[..., 1]).all()


def test_burst_is_cheap_a_third_of_the_time():
    r, cheap = rival("burst"), 0
    for _ in range(9):
        cheap = cheap + (ask(r, view()) == r.floor)
        r.learn(view(), NOTHING)
    assert (cheap == 3).all()


def test_edgeworth_creeps_up_then_crashes():
    r = rival("edgeworth")
    start = r.level.clone()
    r.learn(view(), NOTHING)
    assert (r.level > start).all()
    for _ in range(10):
        assert (r.war == 0).all()
        r.learn(view(best=0.5), NOTHING)
    assert (r.war > 0).all()
    torch.testing.assert_close(ask(r, view()), 0.8 * r.floor)


@pytest.mark.parametrize("name", ["bandit", "spsa", "hillclimb", "qlearn"])
def test_learners_learn(name):
    """In a world where 0.45 pays best and 1.2 pays little, they drift toward what pays."""
    games = 1000
    r, paid = rival(name, games), []
    assert isinstance(r, Learner)
    noise = torch.Generator().manual_seed(1)
    for _ in range(2000):
        q = ask(r, view(games))
        profit = q * torch.exp(-2.2 * q)
        paid.append(profit.mean())
        r.learn(view(games), profit + 0.1 * torch.randn(games, R, generator=noise))
    early, late = torch.stack(paid[:100]).mean(), torch.stack(paid[1000:]).mean()
    assert late > 1.01 * early


def test_generated_rivals_differ():
    r, seen = rival("generated", 400), []
    v = view(400)
    for _ in range(60):
        seen.append(ask(r, v))
        r.learn(v, None)
    low, high = torch.stack(seen).mean(0).flatten().quantile(torch.tensor([0.05, 0.95]))
    assert high - low > 0.4


def test_types_do_not_disturb_each_other():
    from skew.sim import Market

    alone = Market(50, ("static",), seed=3).rivals[0][1]
    mixed = dict(zip(("static", "wander"), (r for _, r in Market(50, ("static", "wander"), seed=3).rivals)))
    assert torch.equal(alone.base, mixed["static"].base)
    assert not torch.equal(mixed["static"].base, mixed["wander"].base)
