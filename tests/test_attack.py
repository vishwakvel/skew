import json

import pytest
import torch

from skew import attack
from skew.agent import Agent
from skew.attack import duel
from skew.baselines import SPECS, back_off, tuned_rule
from skew.rivals import TRAINING
from skew.sim import HEDGE_COST, MARKETS, Market
from skew.views import NEVER, Quote
from tests.test_sim import RULE

RULER = tuned_rule(RULE)


def run(m, maker, steps=80):
    with torch.no_grad():
        return sum(m.step(maker(m.view())) for _ in range(steps))


def test_a_guest_who_copies_a_rival_changes_nothing():
    """Seating the tuned rule as a guest gives the same game as seating it as a rival."""
    a, b = (Market(500, ("rule",), seed=1, rival_rule=RULE, n_rivals=1) for _ in range(2))
    b.seat_guest(RULER, torch.arange(500) < 200)
    assert torch.equal(run(a, RULER), run(b, RULER))


def test_a_guest_only_affects_its_own_games():
    a, b = (Market(500, TRAINING, seed=1, rival_rule=RULE) for _ in range(2))
    b.seat_guest(Agent(seed=0).maker(), torch.arange(500) < 200)
    x, y = run(a, RULER), run(b, RULER)
    assert torch.equal(x[200:], y[200:]) and not torch.allclose(x[:200], y[:200])
    assert b.present[:200, 1].all()


def test_rival_profit_matches_their_real_cash():
    n = 60_000
    m, maker = Market(n, TRAINING, seed=4, rival_rule=RULE), RULER
    cash, expected = torch.zeros(n, 3), torch.zeros(n, 3)
    with torch.no_grad():
        for _ in range(80):
            inv, mid = m.inv[:, 1:].clone(), m.mid
            m.step(maker(m.view()))
            won, quotes = m.won[:, 1:], m.mine[:, 1:]
            price = torch.where(won > 0, quotes[..., 0], quotes[..., 1])
            cut = inv - won - m.inv[:, 1:]  # units given up at the cap
            cash += won * mid[:, None] + won.abs() * price + cut * mid[:, None] - HEDGE_COST * cut.abs()
            expected += m.rival_reward
    gap = (cash + m.inv[:, 1:] * m.mid[:, None] - expected)[m.present[:, 1:]]
    assert abs(gap.mean()) < 3.5 * gap.std() / len(gap) ** 0.5
    assert expected[~m.present[:, 1:]].abs().max() == 0


def test_backing_off_cannot_be_hurt():
    victim, _ = duel(back_off, RULER, games=2000, seed=1)
    assert victim.abs().max() == 0


def test_a_duel_repeats_exactly_and_uses_a_fresh_victim():
    agent = Agent(seed=0)
    a, b = (duel(agent.maker, RULER, games=500, seed=3)[0] for _ in range(2))
    assert torch.equal(a, b)


def test_attacked_rules_are_compared_on_identical_games():
    s = attack._attacked_score(
        SPECS["gated"].start.expand(2, -1), torch.stack([RULE, 0.5 * RULE]), 200, seed=2
    )
    assert torch.equal(s[0], s[1])


def weak():
    """Follows the best price down to anything above -0.2, so a cheap attacker can drag it into losses."""
    never = lambda v: torch.full_like(v.inv, NEVER)
    return lambda v: Quote(*(v.best - 0.05).clamp(-0.2, 0.8).unbind(1), never(v), never(v), never(v))


def harmless():
    far = lambda v: Quote(*[torch.full_like(v.inv, 4.0)] * 5)
    return duel(weak, far, 4000, 5)[0].mean().item()


@pytest.mark.parametrize("kind", ["rule", "network", "honest", "give away"])
def test_every_attacker_hurts_a_weak_victim(kind):
    match kind:
        case "rule":
            a = attack.search_rule(weak, 1, rounds=1, tries=12, games=64)
        case "give away":
            a = attack.fixed_attack(weak)
        case _:
            a = attack.search_network(weak, 1, kind == "honest", episodes=30, games=128)
    assert a.victim_score < harmless() - 3
    assert kind != "honest" or a.profit > -0.5


def test_an_attacker_that_never_breaks_even_is_not_called_honest(monkeypatch):
    real = attack.duel
    monkeypatch.setattr(attack, "duel", lambda *a, **k: (real(*a, **k)[0], torch.full((10,), -1.0)))
    assert attack.search_network(weak, 1, honest=True, episodes=10, games=32) is None


def test_searches_use_the_markets_they_are_given(tmp_path):
    coins = json.loads(MARKETS.read_text())
    calm = min(coins, key=lambda c: coins[c]["vol"])
    (tmp_path / "one.json").write_text(json.dumps({calm: coins[calm]}))
    a, b = (attack.fixed_attack(weak, m).victim_score for m in (MARKETS, tmp_path / "one.json"))
    assert a != b
