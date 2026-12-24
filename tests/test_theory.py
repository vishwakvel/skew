import numpy as np
import pytest

from skew.theory import CAP, IMPACT, Strategy, arrivals, best_response, equilibrium, gain, value

N = 2 * CAP + 1
GRID = np.arange(-CAP, CAP + 1)


def random_strategy(rng, spread=0.4):
    return Strategy(rng.uniform(0, 2 * spread, (N, N)), rng.uniform(0, 2 * spread, (N, N)))


@pytest.fixture(scope="module")
def eq():
    return equilibrium()


def test_best_response_beats_200_random_strategies(eq):
    rng = np.random.default_rng(0)
    for rival in (eq, random_strategy(rng), random_strategy(rng, 1.0)):
        best, worth = best_response(rival)
        assert worth == pytest.approx(value(best, rival))
        for k in range(200):
            other = random_strategy(rng) if k % 2 else nudge(best, rng)
            assert value(other, rival) <= worth + 1e-9


def nudge(s, rng):
    return Strategy(s.ask + rng.normal(0, 0.05, (N, N)), s.bid + rng.normal(0, 0.05, (N, N)))


def test_best_response_never_gains_less_than_zero(eq):
    rng = np.random.default_rng(1)
    assert all(gain(random_strategy(rng)) >= 0 for _ in range(20))


def test_equilibrium_is_stable_and_symmetric(eq):
    assert gain(eq) < 0.001
    # selling when long is the mirror image of buying when short (capped states never quote)
    np.testing.assert_allclose(eq.ask[1:], eq.bid[::-1, ::-1][1:], atol=1e-6)
    assert eq.ask[CAP + 2, CAP] < eq.ask[CAP, CAP] < eq.ask[CAP - 2, CAP]


def test_exact_value_matches_simulation(eq):
    """Play the game with real sampled trades and discounted cash, and compare."""
    rng = np.random.default_rng(2)
    us, rival = random_strategy(rng), random_strategy(rng)
    games, q, r, total = 200_000, 0, 0, 0.0
    q = r = np.zeros(games, int)
    for t in range(350):
        i, j = q + CAP, r + CAP
        total += 0.98**t * -0.01 * q**2
        p = arrivals(us.ask[i, j], rival.ask[j, i], q > -CAP, r > -CAP)
        p += arrivals(us.bid[i, j], rival.bid[j, i], q < CAP, r < CAP)
        u = rng.random(games)
        edges = np.cumsum(p, 0)
        sell, r_sell, buy, r_buy = (
            (u < edges[k]) & (u >= (edges[k - 1] if k else 0)) for k in range(4)
        )
        q2, r2 = q - sell + buy, r - r_sell + r_buy
        move = IMPACT * ((sell | r_sell) * 1 - (buy | r_buy) * 1)
        cash = sell * us.ask[i, j] + buy * us.bid[i, j]
        total += 0.98**t * (cash + move * q2)
        q, r = q2, r2
    assert abs(total.mean() - value(us, rival)) < 3 * total.std() / games**0.5


def test_self_play_learns_in_seconds():
    """Not the gate, just proof that the loop runs and improves on where it starts."""
    from skew.theory import self_play

    start = Strategy(np.ones((N, N)), np.ones((N, N)))
    assert gain(self_play(seed=0, minutes=0.15)) < 0.8 * gain(start)
