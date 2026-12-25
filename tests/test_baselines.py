import dataclasses
import math

import pytest
import torch

from skew.baselines import gated_rule, tuned_rule
from skew.baselines import SPECS, avellaneda_stoikov, back_off, glft, tune
from skew.rivals import TRAINING
from skew.sim import Market, play
from tests.test_rivals import RULE

ZERO = torch.zeros(1)


def view(inv=0.0, move=None):
    """A maker's own view from a fresh market, with chosen inventory and price movement."""
    v = Market(1, ("static",), seed=0).view()
    v.inv = torch.tensor([inv])
    v.move = torch.tensor([math.sqrt(2 / math.pi) * 2.0 if move is None else move])  # sigma = 2
    return v


def test_glft_matches_hand_values():
    gamma, kappa, arrive = 0.1, 1.5, 140.0
    c1, c2 = 0.6453852114, 0.0517172161
    p = torch.tensor([gamma, kappa, arrive, 5.0, 9.0]).log()
    flat, long = glft(p)(view()), glft(p)(view(2.0))
    assert flat.ask.item() == pytest.approx(c1 + c2 / 2, abs=1e-5)
    assert flat.bid.item() == pytest.approx(c1 + c2 / 2, abs=1e-5)
    assert long.bid.item() == pytest.approx(c1 + 5 / 2 * c2, abs=1e-5)
    assert long.ask.item() == pytest.approx(c1 - 3 / 2 * c2, abs=1e-5)


def test_as_matches_hand_values():
    gamma, kappa, horizon = 0.1, 1.5, 0.5  # sigma^2 = 4, so gamma * sigma^2 * horizon = 0.2
    p = torch.tensor([gamma, kappa, horizon, 5.0, 9.0]).log()
    flat, long = avellaneda_stoikov(p)(view()), avellaneda_stoikov(p)(view(2.0))
    half = 0.1 + 0.6453852114
    assert flat.ask.item() == flat.bid.item() == pytest.approx(half, abs=1e-5)
    assert long.ask.item() == pytest.approx(half - 0.4, abs=1e-5)
    assert long.bid.item() == pytest.approx(half + 0.4, abs=1e-5)


@pytest.mark.parametrize("name", ["as", "glft", "rule"])
def test_long_inventory_sells_cheaper_and_buys_dearer(name):
    maker = SPECS[name].build(SPECS[name].start)
    a, b = maker(view()), maker(view(3.0))
    assert b.ask < a.ask and b.bid > a.bid and b.hedge > a.hedge


@pytest.mark.parametrize("name", ["as", "glft"])
def test_wilder_prices_widen_quotes(name):
    maker = SPECS[name].build(SPECS[name].start)
    assert maker(view(move=4.0)).ask > maker(view(move=1.0)).ask


def test_back_off_never_trades():
    m = Market(2000, ("static",), seed=1, skill=1.0)
    for _ in range(100):
        m.step(back_off()(m.view()))
    assert (m.view().inv == 0).all() and (m.realised() == 0).all()


def test_batched_settings_match_single():
    n, spec = 300, SPECS["rule"]
    two = torch.stack([spec.start, spec.start + 0.1])
    each = [play(spec.build(p), n, TRAINING, 3, steps=40, rival_rule=RULE) for p in two]
    rows = two.repeat_interleave(n, 0)
    both = play(spec.build(rows), 2 * n, TRAINING, 3, steps=40, rival_rule=RULE, copies=2)
    torch.testing.assert_close(both.view(2, n), torch.stack(each), atol=2e-3, rtol=1e-3)


# --- the tuner ---

PEAK = torch.linspace(-0.4, 0.5, 11)


def bowl(settings, seed, games=64):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(settings), generator=g) / games**0.5
    return 5 - 3 * ((settings - PEAK) ** 2).sum(-1) + 0.05 * noise


def test_tuner_finds_a_known_peak():
    t = tune(torch.zeros(11), torch.full((11,), 0.4), bowl, seed=0)
    assert t.levelled_off
    torch.testing.assert_close(t.settings, PEAK, atol=0.05, rtol=0)


def test_reported_score_uses_fresh_games():
    seeds = []

    def spy(settings, seed):
        seeds.append((len(settings), seed))
        return bowl(settings, seed)

    t = tune(torch.zeros(11), torch.full((11,), 0.4), spy, seed=0)
    searched = {s for n, s in seeds if n > 1}
    final = [s for n, s in seeds if n == 1]
    assert final and not searched & set(final)
    assert t.score == pytest.approx(5, abs=0.1)


def test_unfinished_search_says_so():
    t = tune(torch.zeros(2), torch.ones(2), lambda s, seed: s.sum(-1).exp(), seed=0, max_rounds=3)
    assert t.levelled_off is False and t.rounds == 3


def test_saved_settings_are_complete_and_settled():
    import json

    from skew.baselines import best_makers
    from skew.data import CONFIGS

    rules = json.loads((CONFIGS / "rules.json").read_text())
    for name, spec in SPECS.items():
        tries = rules[name]
        assert len(tries) == 6 and tries[0]["levelled_off"]
        assert tries[0]["score"] == max(t["score"] for t in tries)
        assert len(tries[0]["settings"]) == len(spec.start)
    assert set(best_makers()) == {*SPECS, "back_off"}


def test_gated_rule_stops_when_rivals_are_far_cheaper_or_jumps_are_common():
    n = 3
    m = Market(n, ("static",), seed=1)
    settings = torch.cat([SPECS["rule"].start, torch.tensor([0.7, 0.3, 0.0, 0.0, 0.1])])
    level = lambda best, jumps: dataclasses.replace(
        m.view(), best=torch.full((n, 2), best), jump_size=torch.full((n,), jumps), inv=torch.zeros(n)
    )
    q = lambda v: gated_rule(settings)(v)
    calm, plain = level(0.6, 0.1), tuned_rule(settings[:12])
    assert torch.equal(q(calm).ask, plain(calm).ask) and (q(calm).ask_off < 0).all()
    assert (q(level(-0.6, 0.1)).ask_off > 5).all() and (plain(level(-0.6, 0.1)).ask_off < 0).all()
    assert (q(level(0.6, 3.0)).bid_off > q(calm).bid_off).all()
