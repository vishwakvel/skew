import pytest
import torch
from skew.retired import RETIRED

from skew.rivals import DEVELOPMENT, RIVALS, TRAINING, Rival
from skew.sim import Market
from skew.views import Quote, View

CLASH = {*TRAINING, *DEVELOPMENT} & set(RETIRED)
RIVALS.update(RETIRED)
torch.set_num_threads(2)
G, R = 200, 3
NOTHING = torch.zeros(G, R)
LEARNERS, GENERATORS = ("replier", "gradient", "breeder"), ("tree", "automaton")


def rival(name, games=G, seed=0, copies=1):
    return RETIRED[name](games, R, torch.Generator().manual_seed(seed), copies)


def view(games=G, **known):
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


def market_quotes(name, seed=5, copies=1, steps=120):
    """Everything this type quotes in a real market where it holds every seat."""
    m, seen = Market(G, (name,), seed, n_rivals=3, copies=copies), []
    r = m.rivals[0][1]
    original = r.quote
    r.quote = lambda v: seen.append(original(v)) or seen[-1]
    for _ in range(steps):
        m.step(maker(m.view()))
    return torch.stack(seen)


def test_the_set():
    assert len(RETIRED) == 8 and not CLASH
    assert all(issubclass(c, Rival) and c.__doc__ and n == c.__name__.lower() for n, c in RETIRED.items())


@pytest.mark.parametrize("name", RETIRED)
def test_quotes_in_the_market(name):
    q = market_quotes(name)
    assert q.shape == (120, G, R, 2) and torch.isfinite(q).all()
    assert q.min() > -1.5 and q.max() < 4 and 0.15 < q.median() < 1.4
    assert ((q > -0.3) & (q < 2.5)).float().mean() > 0.98
    assert torch.equal(q, market_quotes(name))
    assert not torch.equal(q, market_quotes(name, seed=6))
    assert q.mean((0, 3)).std() > 0.05  # seats differ


@pytest.mark.parametrize("name", RETIRED)
def test_copies_are_identical(name):
    q = market_quotes(name, copies=2)
    assert torch.equal(q[:, : G // 2], q[:, G // 2 :])


@pytest.mark.parametrize("name", RETIRED)
def test_leaves_the_view_alone(name):
    r, v = rival(name), view(inv=2, won=1, last_trade=1, last_move=0.5)
    before = {k: x.clone() for k, x in vars(v).items()}
    r.quote(v)
    r.learn(v, NOTHING + 0.2)
    assert all(torch.equal(x, before[k]) for k, x in vars(v).items())


@pytest.mark.parametrize("name", set(RETIRED) - {"tree"})
def test_leans_against_inventory(name):
    a, b = (rival(name).quote(view(inv=i)) for i in (0, 2))
    assert (b[..., 0] <= a[..., 0]).all() and (b[..., 1] >= a[..., 1]).all()
    assert (b < a).any()


def average_price_after_learning(name, best_price, steps=600, games=400):
    """A toy world where customers trade only near or below `best_price`."""
    r, luck, late = rival(name, games), torch.Generator().manual_seed(1), []
    v = view(games)
    for k in range(steps):
        q = r.quote(v)
        p = 0.45 * torch.sigmoid(12 * (best_price - q))
        u = torch.rand(games, R, generator=luck)
        sold = u < p[..., 0]
        bought = ~sold & (u < p.sum(-1))
        won = sold.float() - bought.float()
        profit = sold * (q[..., 0] - 0.15) + bought * (q[..., 1] - 0.15)
        v = view(games, mine=q, won=won, last_trade=won[:, :1])
        r.learn(v, profit)
        if k >= steps - 100:
            late.append(q.mean())
    return torch.stack(late).mean()


@pytest.mark.parametrize("name", LEARNERS)
def test_learners_respond_to_what_pays(name):
    assert average_price_after_learning(name, 1.1) > average_price_after_learning(name, 0.5) + 0.08


@pytest.mark.parametrize("name", ("gradient", "breeder", "drawdown"))
def test_profit_alone_changes_behaviour(name):
    a, b = rival(name), rival(name)
    for k in range(60):
        for r, sign in ((a, 1), (b, -1)):
            q = r.quote(view())
            r.learn(view(), sign * (q.mean(-1) - 0.6))
    assert ((a.quote(view()) - b.quote(view())).abs() > 0.02).float().mean() > 0.5


@pytest.mark.parametrize("name", GENERATORS)
def test_generators_differ_in_structure(name):
    """Seats differ in how they react to the same events, not only in their average price."""
    r, seen = rival(name), []
    for k in range(60):
        won = float(k % 7 == 0) - float(k % 11 == 0)
        v = view(
            won=won,
            last_trade=float(k % 3 == 0),
            flow_fast=0.6 * (-1) ** (k // 5),
            last_move=1.5 * (-1) ** k,
            best=0.5 + 0.1 * (k % 5),
            best_fast=0.5 + 0.1 * (k % 5),
        )
        seen.append(ask(r, v))
        r.learn(v, NOTHING)
    paths = torch.stack(seen).flatten(1)
    paths = paths - paths.mean(0)
    moving = paths[:, paths.std(0) > 0.02]
    assert moving.shape[1] > 0.6 * G * R
    alike = torch.corrcoef(moving.T).abs()
    assert alike.median() < 0.5


# --- one test per type for what makes it special ---


def test_laggard_is_cheap_on_the_side_the_price_moved_to_and_recovers():
    r = rival("laggard")
    start = r.quote(view())
    r.learn(view(last_move=1.5), NOTHING)
    q = r.quote(view())
    assert (q[..., 0] < start[..., 0]).all() and (q[..., 1] > start[..., 1]).all()
    for _ in range(60):
        r.learn(view(), NOTHING)
    torch.testing.assert_close(r.quote(view()), start)


def test_unwinder_keeps_selling_until_flat():
    r = rival("unwinder")
    r.learn(view(inv=1), NOTHING)
    calm = r.quote(view(inv=1))
    r.learn(view(inv=5), NOTHING)
    r.learn(view(inv=1), NOTHING)
    q = r.quote(view(inv=1))
    torch.testing.assert_close(q[..., 0], r.floor)
    torch.testing.assert_close(q[..., 1], r.ceiling + 0.3)
    r.learn(view(inv=0), NOTHING)
    torch.testing.assert_close(r.quote(view(inv=1)), calm)


def test_drawdown_widens_after_losses_and_forgets_slowly():
    r = rival("drawdown")
    start = ask(r, view())
    r.learn(view(), NOTHING + 3)
    torch.testing.assert_close(ask(r, view()), start)
    r.learn(view(inv=2, last_move=-2), NOTHING)
    hurt = ask(r, view())
    assert (hurt > start).all()
    for _ in range(100):
        r.learn(view(), NOTHING)
    assert (ask(r, view()) < hurt).all() and (ask(r, view()) > start).all()


def test_replier_charges_more_when_rivals_do_and_when_trades_cost_more():
    r = rival("replier")
    low, high = (ask(r, view(best=b, best_fast=b)) for b in (0.4, 1.2))
    assert (high > low).all()
    cheap, dear = rival("replier"), rival("replier")
    for _ in range(40):
        cheap.learn(view(won=1, last_move=-0.5), NOTHING)
        dear.learn(view(won=1, last_move=0.5), NOTHING)
    assert (dear.cost > cheap.cost).all() and ask(dear, view()).mean() > ask(cheap, view()).mean() + 0.05


def test_replier_finds_the_best_price_for_what_it_believes():
    r = rival("replier")
    r.probe = torch.zeros(G, R, 2)
    grid = torch.linspace(0.15, 1.4, 1251)
    for best in (0.2, 0.7, 1.5):
        win = torch.sigmoid(r.appeal[..., None] - r.slope[..., None] * (grid - best))
        want = grid[(win * (grid - r.cost[..., None])).argmax(-1)]
        torch.testing.assert_close(ask(r, view(best=best, best_fast=best)), want, atol=0.01, rtol=0)


def test_gradient_repeats_trials_that_paid():
    r = rival("gradient")
    r.quote(view())
    tried, before = r.trial.sum(-1), r.weights[..., 0]
    r.learn(view(), NOTHING + 0.5)
    moved = r.weights[..., 0] - before
    inside = before.abs() < 1.1
    assert (torch.sign(moved) == torch.sign(tried))[inside].all()


def test_breeder_keeps_the_best_and_replaces_only_the_worst():
    r = rival("breeder")
    r.tick = torch.zeros(G, R)
    old = r.genes
    for k in range(24):
        assert torch.equal(r.genes, old)
        r.learn(view(), NOTHING + [0.3, 0.1, -0.2, 0.2][k // 6])
    assert torch.equal(r.genes[:, :, [0, 1, 3]], old[:, :, [0, 1, 3]])
    assert ((r.genes[:, :, 2] - old[:, :, 0]).abs() < 5 * r.MUTATION).all()
    assert (r.genes[:, :, 2] != old[:, :, 2]).any(-1).all()


def test_tree_follows_its_questions_to_a_leaf():
    r = rival("tree")
    r.asks, r.cut = torch.zeros_like(r.asks), torch.zeros_like(r.cut)  # every question: am I long?
    torch.testing.assert_close(r.quote(view(inv=-1)), r.leaned(r.leaf[:, :, 0], view(inv=-1)))
    torch.testing.assert_close(r.quote(view(inv=1)), r.leaned(r.leaf[:, :, 7], view(inv=1)))


def test_automaton_changes_mood_as_its_table_says():
    r = rival("automaton")
    table = r.table.view(G, R, 5, 5)
    cases = [({}, 0), ({"best": 0.5}, 1), ({"last_trade": 1}, 2)]
    cases += [({"last_trade": 1, "won": 1}, 3), ({"last_trade": -1, "won": -1}, 4)]
    for known, event in cases:
        want = table[..., event].gather(2, r.mood[..., None])[..., 0]
        r.learn(view(**known), NOTHING)
        assert torch.equal(r.mood, want)
        prices = r.prices.gather(2, want[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        torch.testing.assert_close(r.quote(view()), prices)
