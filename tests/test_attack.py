import torch

from skew import attack
from skew.agent import Agent
from skew.attack import duel
from skew.baselines import back_off, tuned_rule
from skew.rivals import TRAINING
from skew.sim import HEDGE_COST, Market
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
    s = attack._attacked_score(torch.stack([RULE, RULE]), torch.stack([RULE, 0.5 * RULE]), 200, seed=2)
    assert torch.equal(s[0], s[1])
