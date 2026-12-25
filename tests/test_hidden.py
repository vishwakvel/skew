import pytest
import torch
from skew.hidden import HIDDEN

from skew.rivals import DEVELOPMENT, RIVALS, TRAINING, Rival
from skew.retired import RETIRED
from skew.sim import Market
from skew.views import Quote, View

CLASH = {*TRAINING, *DEVELOPMENT, *RETIRED} & set(HIDDEN)
RIVALS.update(HIDDEN)
torch.set_num_threads(1)
G, R = 200, 3
NOTHING = torch.zeros(G, R)
LEARNERS, GENERATORS = ("council", "surveyor", "satisficer"), ("recall", "program")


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
    r.quote(v)
    r.learn(v, NOTHING + 0.2)
    assert all(torch.equal(x, before[k]) for k, x in vars(v).items())


@pytest.mark.parametrize("name", set(HIDDEN) - {"breakeven", *GENERATORS})
def test_leans_against_inventory(name):
    a, b = (rival(name).quote(view(inv=i)) for i in (0, 2))
    assert (b[..., 0] < a[..., 0]).all() and (b[..., 1] > a[..., 1]).all()


# --- learning ---


def average_price_after_learning(name, best_price, steps=800, games=400):
    """A toy world where customers trade only near or below `best_price`."""
    r, luck, late = rival(name, games), torch.Generator().manual_seed(1), []
    v = view(games)
    for k in range(steps):
        q = r.quote(v)
        p = 0.45 * torch.sigmoid(12 * (best_price - q))
        u = torch.rand(games, R, generator=luck)
        sold = u < p[..., 0]
        bought = ~sold & (u < p.sum(-1))
        r.learn(v, sold * (q[..., 0] - 0.15) + bought * (q[..., 1] - 0.15))
        if k >= steps - 200:
            late.append(q.mean())
    return torch.stack(late).mean()


@pytest.mark.parametrize("name", LEARNERS)
def test_learners_move_toward_what_pays(name):
    """The view never changes here, so only profit can tell the two worlds apart."""
    assert average_price_after_learning(name, 1.1) > average_price_after_learning(name, 0.5) + 0.08


@pytest.mark.parametrize("name", LEARNERS)
def test_profit_alone_changes_behaviour(name):
    a, b = rival(name), rival(name)
    assert torch.equal(a.quote(view()), b.quote(view()))
    for _ in range(100):
        for r, sign in ((a, 1), (b, -1)):
            r.learn(view(), sign * (r.quote(view()).mean(-1) - 0.6))
    assert ((a.quote(view()) - b.quote(view())).abs() > 0.02).float().mean() > 0.5


# --- generators ---


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_differ_in_structure(name):
    """Seats differ in how they react to the same events, not only in their average price."""
    r, luck, seen = rival(name), torch.Generator().manual_seed(2), []
    for _ in range(80):
        x = torch.randn(9, generator=luck).tolist()
        known = {"best": 0.7 + 0.2 * x[0], "best_fast": 0.7 + 0.1 * x[1], "mine_slow": 0.7 + 0.15 * x[2]}
        known |= {"flow_fast": 0.3 * x[3], "flow_slow": 0.2 * x[4], "ret_fast": 0.5 * x[5]}
        known |= {"ret_slow": 0.2 * x[6], "last_move": 1.5 * x[7], "move": 1.5 + 0.4 * x[8]}
        seen.append(ask(r, view(**known)))
    paths = torch.stack(seen).flatten(1)
    paths = paths - paths.mean(0)
    moving = paths[:, paths.std(0) > 0.02]
    assert moving.shape[1] > 0.6 * G * R
    assert torch.corrcoef(moving.T).abs().median() < 0.5


# --- one test per type for what makes it special ---


def test_actuary_prices_danger_and_ignores_rivals():
    r = rival("actuary")
    calm = ask(r, view())
    assert torch.equal(calm, ask(r, view(best=0.2, best_fast=0.2, best_slow=0.2)))
    for danger in ({"move": 2.5}, {"impact": 0.5}, {"jump_size": 0.5}):
        assert (ask(r, view(**danger)) > calm).all()
    q = r.quote(view(flow_slow=0.5))
    assert (q[..., 0] >= q[..., 1]).all()


def test_breakeven_will_not_sell_below_what_it_paid():
    r = rival("breakeven")
    r.learn(view(inv=1, won=-1, mine=0.5, last_move=-1), NOTHING)  # bought at -0.5, now 1 lower
    torch.testing.assert_close(r.entry, NOTHING + 0.5)
    want = torch.minimum(torch.maximum(0.5 + r.edge, r.floor), r.patience)
    torch.testing.assert_close(ask(r, view(inv=1)), want)
    r.learn(view(inv=2, won=-1, mine=0.5), NOTHING)  # averages 0.5 and -0.5
    torch.testing.assert_close(r.entry, NOTHING)
    r.learn(view(inv=2, last_move=-5), NOTHING)
    torch.testing.assert_close(ask(r, view(inv=2)), r.patience)
    r.learn(view(inv=2, last_move=10), NOTHING)
    torch.testing.assert_close(ask(r, view(inv=2)), r.floor)
    r.learn(view(inv=0), NOTHING)
    assert (r.entry == 0).all()


def test_breakeven_treats_a_short_the_same_way():
    r = rival("breakeven")
    r.learn(view(inv=-1, won=1, mine=0.5, last_move=5), NOTHING)
    torch.testing.assert_close(r.quote(view(inv=-1))[..., 1], r.patience)


def test_daytrader_hurries_to_be_flat_by_the_close():
    r = rival("daytrader")
    r.tick = torch.zeros(G, R)
    morning = r.quote(view(inv=2))
    r.tick = r.day - 1
    evening = r.quote(view(inv=2))
    assert (evening[..., 1] > morning[..., 1] + 0.1).all()
    assert (evening[..., 1] - evening[..., 0] > morning[..., 1] - morning[..., 0]).all()
    r.learn(view(), NOTHING)
    torch.testing.assert_close(r.quote(view(inv=2)), morning)


def test_council_trusts_the_adviser_who_pays():
    r = rival("council")
    for _ in range(400):
        r.learn(view(), torch.where(r.chosen == 3, 0.2, 0.0))
    assert (r.trust.argmax(-1) == 3).float().mean() > 0.9
    assert (r.chosen == 3).float().mean() > 0.6


def test_surveyor_finds_the_top_of_the_curve():
    r, luck = rival("surveyor"), torch.Generator().manual_seed(3)
    for _ in range(1500):
        profit = 0.3 - (ask(r, view()) - 0.9) ** 2
        r.learn(view(), profit + 0.1 * torch.randn(G, R, generator=luck))
    r.trial = NOTHING
    assert ((ask(r, view()) - 0.9).abs() < 0.1).float().mean() > 0.9


def test_satisficer_keeps_a_price_that_is_good_enough():
    happy, sad = rival("satisficer"), rival("satisficer")
    start = happy.level
    for _ in range(36):
        happy.learn(view(), NOTHING + 0.2)
        sad.learn(view(), NOTHING)
    assert torch.equal(happy.level, start)
    assert (sad.level != start).all()


def test_recall_repeats_the_prices_of_a_situation_it_knows():
    r = rival("recall")
    r.cases = torch.full_like(r.cases, 2.0)
    r.cases[:, :, 4] = 0  # the fifth case is a quiet market
    r.size = (r.cases**2).sum(-1)
    torch.testing.assert_close(r.quote(view()), r.prices[:, :, 4], atol=1e-3, rtol=0)


def test_program_runs_its_lines_in_order():
    r = rival("program")
    r.facts = torch.zeros_like(r.facts)  # every line reads the best price, worth 1 here
    r.scale = torch.tensor([1.0, 0.5, 2.0, -1.0]).expand(G, R, 4)
    lines = torch.tensor([0, 2, 3])  # add 0.5, times 2, then halve and turn round because the last is below 0
    r.uses = (torch.arange(4)[:, None] == lines)[..., None, None, None]
    x = -0.5 * (1 + 0.5) * 2
    want = (r.base + r.swing[..., 0] * torch.tanh(torch.tensor(x))).clamp(min=0.15)
    torch.testing.assert_close(ask(r, view(best=0.9)), want)
