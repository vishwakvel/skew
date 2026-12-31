import pytest
import torch
from skew.hidden_3 import HIDDEN

from skew.hidden import HIDDEN as SECOND
from skew.retired import RETIRED
from skew.rivals import DEVELOPMENT, RIVALS, TRAINING, Rival
from skew.sim import Market
from skew.views import CAP, Quote, View

CLASH = {*TRAINING, *DEVELOPMENT, *RETIRED, *SECOND} & set(HIDDEN)
RIVALS.update(HIDDEN)
torch.set_num_threads(1)
G, R = 200, 3
NOTHING = torch.zeros(G, R)
LEARNERS, GENERATORS = ("regretful", "stockkeeper", "fairweather"), ("melody", "reflex")


def rival(name, games=G, seed=0, copies=1):
    return HIDDEN[name](games, R, torch.Generator().manual_seed(seed), copies)


def view(games=G, **known):
    """Every rival sees 0.7 everywhere and nothing happening, unless told otherwise."""
    one = {"inv": 0, "won": 0, "share": 0.3}
    two = dict.fromkeys(("mine", "mine_slow", "best", "best_fast", "best_slow"), 0.7)
    public = dict.fromkeys(("last_trade", "flow_fast", "flow_slow", "ret_fast", "ret_slow"), 0)
    public |= {"last_move": 0, "move": 1.5, "impact": 0, "jump_size": 0.1, "last_jump": 0}
    shapes = ((one, (games, R)), (two, (games, R, 2)), (public, (games, 1)))
    return View(
        **{
            k: known[k] if isinstance(known.get(k), torch.Tensor) else torch.full(s, float(known.get(k, x)))
            for fields, s in shapes
            for k, x in fields.items()
        }
    )


def ask(r, v):
    return r.quote(v)[..., 0]


def maker(v):
    x = torch.full_like(v.inv, 0.7)
    return Quote(x, x, 10 * (v.inv.abs() - 3), x - 20, x - 20)


def market_quotes(name, seed=5, copies=1, steps=150):
    """Everything this type quotes in a real market where it holds every seat."""
    m, seen = Market(G, (name,), seed, n_rivals=3, copies=copies), []
    r = m.rivals[0][1]
    original = r.quote
    r.quote = lambda v: seen.append(original(v)) or seen[-1]
    for _ in range(steps):
        m.step(maker(m.view()))
    return torch.stack(seen)


def test_the_set():
    assert len(HIDDEN) == 8 and not CLASH
    assert all(issubclass(c, Rival) and c.__doc__ and n == c.__name__.lower() for n, c in HIDDEN.items())


@pytest.mark.parametrize("name", HIDDEN)
def test_quotes_in_the_market(name):
    q = market_quotes(name)
    assert q.shape == (150, G, R, 2) and torch.isfinite(q).all()
    assert q.min() > -1.5 and q.max() < 4 and 0.15 < q.median() < 1.4
    assert ((q > -0.3) & (q < 2.5)).float().mean() > 0.98
    assert torch.equal(q, market_quotes(name))
    assert not torch.equal(q, market_quotes(name, seed=6))
    assert q.mean((0, 3)).std() > 0.05  # seats differ


@pytest.mark.parametrize("name", HIDDEN)
def test_copies_are_identical(name):
    q = market_quotes(name, copies=2)
    assert torch.equal(q[:, : G // 2], q[:, G // 2 :])


@pytest.mark.parametrize("name", HIDDEN)
def test_leaves_the_view_alone(name):
    r, v = rival(name), view(inv=2, won=1, last_trade=1, last_move=0.5)
    before = {k: x.clone() for k, x in vars(v).items()}
    for _ in range(3):
        r.quote(v)
        r.learn(v, NOTHING + 0.2)
    assert all(torch.equal(x, before[k]) for k, x in vars(v).items())


@pytest.mark.parametrize("name", sorted(set(HIDDEN) - {"gridbot"}))
def test_leans_against_inventory(name):
    a, b = (rival(name).quote(view(inv=i)) for i in (0, 2))
    assert (b[..., 0] < a[..., 0]).all() and (b[..., 1] > a[..., 1]).all()


# --- learning ---


@pytest.mark.parametrize("name", LEARNERS)
def test_profit_alone_changes_behaviour(name):
    """Two copies see exactly the same market and differ only in what they are told they earned."""
    a, b = rival(name), rival(name)
    for k in range(100):
        side = 1 - 2 * (k % 2)
        v = view(inv=k % 2, won=side, last_trade=side)
        assert k or torch.equal(a.quote(v), b.quote(v))
        for r, profit in ((a, 0.8), (b, -0.2)):
            r.quote(v)
            r.learn(v, NOTHING + (profit if side > 0 else 0.1))
    differs = (a.quote(view()) - b.quote(view())).abs().amax(-1) > 0.02
    assert differs.float().mean() > 0.5


# --- generators ---


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_differ_in_structure(name):
    """Seats differ in how they behave through the same events, not only in their average price."""
    r, luck, seen = rival(name), torch.Generator().manual_seed(2), []
    for k in range(100):
        x = torch.randn(5, generator=luck).tolist()
        won = float(k % 7 == 0) - float(k % 11 == 5)
        known = {"won": won, "last_trade": won or float(k % 3 == 0), "last_move": 1.5 * x[0]}
        known |= {"best": 0.7 + 0.2 * x[1], "best_fast": 0.7 + 0.1 * x[2], "last_jump": x[3] * (x[4] > 1)}
        r.learn(view(**known), NOTHING)
        seen.append(ask(r, view()))
    paths = torch.stack(seen).flatten(1)
    paths = paths - paths.mean(0)
    moving = paths[:, paths.std(0) > 0.02]
    assert moving.shape[1] > 0.6 * G * R
    assert torch.corrcoef(moving.T).abs().median() < 0.5


# --- one test per type for what makes it special ---


def test_gridbot_trades_around_its_last_price_and_starts_again_when_left_behind():
    r = rival("gridbot")
    r.step, r.reach = NOTHING + 0.6, NOTHING + 2
    r.floor, r.ceiling = NOTHING + 0.15, NOTHING + 1
    torch.testing.assert_close(r.quote(view()), torch.full((G, R, 2), 0.6))
    r.learn(view(won=1, mine=0.4, last_move=0.1), NOTHING)  # sold 0.4 above the old mid, 0.3 above the new
    torch.testing.assert_close(r.quote(view())[0, 0], torch.tensor([0.9, 0.3]))
    r.learn(view(last_move=0.5), NOTHING)  # nothing traded, so the grid stays where it is
    torch.testing.assert_close(r.quote(view())[0, 0], torch.tensor([0.4, 0.8]))
    r.learn(view(last_move=5), NOTHING)
    torch.testing.assert_close(r.quote(view()), torch.full((G, R, 2), 0.6))


def test_cherrypicker_competes_only_where_the_others_are_dear():
    r, best = rival("cherrypicker"), torch.tensor([1.2, 0.3]).expand(G, R, 2)
    q = r.quote(view(best=best))
    torch.testing.assert_close(q[..., 0], 1.2 - r.edge)
    torch.testing.assert_close(q[..., 1], 0.3 + r.retreat)


def test_forecaster_learns_which_way_trades_push_the_price():
    follow, fade = rival("forecaster"), rival("forecaster")
    luck = torch.Generator().manual_seed(4)
    before = torch.zeros(G, 1)
    for _ in range(400):
        trade = torch.where(torch.rand(G, 1, generator=luck) < 0.5, 1.0, -1.0)
        follow.learn(view(last_trade=trade, last_move=before), NOTHING)
        fade.learn(view(last_trade=trade, last_move=-before), NOTHING)
        before = trade  # the next move repeats this trade in one world and undoes it in the other
    q, p = (r.quote(view()) for r in (follow, fade))
    up = trade[..., 0] > 0
    assert (q[up][..., 0] > q[up][..., 1]).all() and (p[up][..., 0] < p[up][..., 1]).all()


def test_regretful_moves_to_the_price_it_wishes_it_had_used():
    late = {}
    for best in (0.5, 1.2):
        r = rival("regretful")
        for _ in range(200):
            r.learn(view(last_trade=1, best=best), NOTHING)
        late[best] = r.PRICES[r.arm].mean()
    assert late[1.2] > late[0.5] + 0.2


def test_regretful_stays_put_while_it_has_nothing_to_regret():
    r = rival("regretful")
    start = r.arm
    for _ in range(50):
        r.learn(view(last_trade=1, won=1, best=0.5), NOTHING + 0.9)
    assert torch.equal(r.arm, start)


def test_stockkeeper_charges_for_the_change_in_worth():
    r = rival("stockkeeper")
    r.worth = torch.zeros_like(r.worth)
    r.worth[..., CAP + 1] = 0.2  # holding one unit is worth 0.2 more than anything else
    q = r.quote(view())
    torch.testing.assert_close(q[..., 0], r.base)
    torch.testing.assert_close(q[..., 1], r.base - 0.2)


def test_stockkeeper_learns_to_avoid_inventory_that_loses():
    r = rival("stockkeeper")
    start = r.worth
    r.held = NOTHING + 2
    r.learn(view(inv=2, last_move=-1), NOTHING)
    moved = r.worth - start
    assert (moved[..., CAP + 2] < 0).all()
    assert (moved != 0).sum(-1).eq(1).all()


def test_fairweather_learns_each_kind_of_weather_separately():
    r = rival("fairweather")
    calm, storm = {"move": 0.5}, {"move": 3, "flow_slow": 0.5}
    before = {k: ask(r, view(**w)) for k, w in (("calm", calm), ("storm", storm))}
    for _ in range(40):
        r.quote(view(**storm))
        r.learn(view(won=1, last_move=1, **storm), NOTHING + 0.3)  # sells, then the price runs away
    assert (ask(r, view(**storm)) > before["storm"] + 0.1).float().mean() > 0.9
    assert (ask(r, view(**calm)) - before["calm"]).abs().max() < 0.2


def test_melody_repeats_its_tune_and_a_trade_moves_its_place():
    r = rival("melody")
    r.tick, r.hold, r.length = NOTHING, NOTHING + 2, NOTHING + 5
    heard = []
    for _ in range(20):
        heard.append(r.quote(view()))
        r.learn(view(), NOTHING)
    want = r.notes[:, :, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]].movedim(2, 0)
    assert torch.equal(torch.stack(heard), torch.cat([want, want]))
    r.jumps, r.target = torch.tensor([True, False]).expand(G, R, 2), torch.full((G, R, 2), 3.0)
    r.learn(view(won=-1), NOTHING)
    assert torch.equal(r.quote(view()), r.notes[:, :, 0])
    r.learn(view(won=1), NOTHING)
    assert torch.equal(r.quote(view()), r.notes[:, :, 3])


def test_reflex_kicks_fade_at_their_own_speeds():
    r = rival("reflex")
    calm = r.quote(view())
    r.learn(view(last_trade=1, last_move=2, last_jump=1), NOTHING)
    kicked = r.quote(view())
    assert ((kicked - calm).abs().amax(-1) > 0.02).float().mean() > 0.8
    torch.testing.assert_close(r.sign[..., 1:4], torch.ones(G, R, 3))
    for _ in range(3):
        r.learn(view(), NOTHING)
    torch.testing.assert_close(r.sign[..., 1:4], r.fade[..., 1:4] ** 3)
    for _ in range(400):
        r.learn(view(), NOTHING)
    torch.testing.assert_close(r.quote(view()), calm, atol=1e-3, rtol=0)
