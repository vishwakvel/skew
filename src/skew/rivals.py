"""Rival dealers. Each class plays every rival slot of every game at once; the market then
keeps the quotes of whichever type sits in each slot. Rivals see only a `View`.

`learn` is called after each step with the new view and the slot's own trading profit.
"""

import torch
from torch import Generator, Tensor

from skew.baselines import tuned_rule
from skew.views import CAP, SIDE, View

LEVELS = torch.tensor([0.25, 0.45, 0.65, 0.9, 1.2])
LOWEST, HIGHEST = 0.15, 1.3


class Rival:
    """Shared random character: usual distance, inventory lean, floor and ceiling."""

    def __init__(self, games: int, slots: int, gen: Generator, copies: int = 1):
        self.gen, self.shape, self.copies = gen, (games, slots), copies
        v = self.rand(6)
        self.base = 0.3 + 0.9 * v[..., 0]
        self.lean = 0.02 + 0.13 * v[..., 1]
        self.edge = 0.02 + 0.13 * v[..., 2]
        self.floor = 0.15 + 0.4 * v[..., 3]
        self.ceiling = 0.7 + 0.6 * v[..., 4]
        self.level = 0.3 + 0.7 * v[..., 0]
        self.mix = v[..., 5]
        self.tick = (100 * self.rand()).floor()  # everyone's clock starts at a different time
        self.setup()

    def rand(self, *more: int) -> Tensor:
        return self._draw(torch.rand, more)

    def randn(self, *more: int) -> Tensor:
        return self._draw(torch.randn, more)

    def _draw(self, how, more: tuple[int, ...]) -> Tensor:
        games, slots = self.shape
        x = how(games // self.copies, slots, *more, generator=self.gen)
        return x.repeat(self.copies, *[1] * (x.ndim - 1)) if self.copies > 1 else x

    def level_choice(self) -> Tensor:
        return (self.rand() * len(LEVELS)).long()

    def coin(self) -> Tensor:
        return torch.where(self.rand() < 0.5, 1.0, -1.0)

    def setup(self) -> None: ...

    def quote(self, v: View) -> Tensor:
        raise NotImplementedError

    def learn(self, v: View, profit: Tensor) -> None: ...

    def leaned(self, distance: Tensor, v: View) -> Tensor:
        """Same distance on both sides, or one per side, shifted against inventory."""
        distance = distance if distance.ndim == 3 else distance[..., None]
        return distance + SIDE * (self.lean * v.inv)[..., None]


def beaten(v: View) -> Tensor:
    return (v.best < v.mine - 0.03).any(-1)


# --- used in training ---


class Static(Rival):
    def quote(self, v):
        return self.leaned(self.base, v)


class Undercut(Rival):
    def quote(self, v):
        cheaper = torch.maximum(v.best - self.edge[..., None], self.floor[..., None])
        return self.leaned(torch.minimum(cheaper, self.ceiling[..., None]), v)


class Match(Rival):
    def quote(self, v):
        toward = 0.7 * v.mine + 0.3 * (v.best + 0.03)
        return torch.minimum(torch.maximum(toward, self.floor[..., None]), self.ceiling[..., None])


class Grudge(Rival):
    """Quotes wide until undercut, then punishes for 20 steps."""

    def setup(self):
        self.angry = torch.zeros(self.shape)

    def quote(self, v):
        return self.leaned(torch.where(self.angry > 0, self.floor * 0.8, self.ceiling), v)

    def learn(self, v, profit):
        self.angry = torch.where(beaten(v), 20.0, (self.angry - 1).clamp(min=0))


class Generated(Rival):
    """A random small recurrent network, so every one has its own personality."""

    def setup(self):
        self.a = 0.6 * self.randn(6, 6)
        self.b = 2 * self.randn(6, 10) * self.rand(1, 1)
        self.c = 0.45 * self.randn(2, 6)
        self.swing, self.offset = 0.6 * self.rand(), 0.2 * (self.rand() - 0.5)
        self.z = torch.zeros(*self.shape, 6)

    def quote(self, v):
        wiggle = self.swing[..., None] * torch.tanh((self.c @ self.z[..., None])[..., 0])
        return self.leaned(0.3 + 0.8 * self.mix[..., None] + wiggle, v) + SIDE * self.offset[..., None]

    def learn(self, v, profit):
        one = [v.inv / CAP, v.won.abs(), v.flow_fast.expand(self.shape), v.flow_slow.expand(self.shape)]
        two = [v.best - 0.6, v.mine.clamp(max=2) - 0.6, v.best_slow - 0.6]
        seen = torch.cat([*two, torch.stack(one, -1)], -1)
        self.z = torch.tanh((self.a @ self.z[..., None] + self.b @ seen[..., None])[..., 0])


class Learner(Rival):
    """Adds up profit over blocks of 12 steps, then reconsiders."""

    BLOCK = 12

    def setup(self):
        self.earned, self.before = torch.zeros(self.shape), torch.full(self.shape, -9.0)
        self.way = self.coin()
        self.start()

    def start(self) -> None: ...

    def rethink(self, v: View, due: Tensor) -> None:
        raise NotImplementedError

    def quote(self, v):
        return self.leaned(self.level, v)

    def learn(self, v, profit):
        self.earned = self.earned + profit
        due = self.tick % self.BLOCK == 0
        self.rethink(v, due)
        self.before = torch.where(due, self.earned, self.before)
        self.earned = torch.where(due, 0.0, self.earned)
        self.tick = self.tick + 1

    def explore(self, best: Tensor, arm: Tensor, due: Tensor) -> Tensor:
        other = self.level_choice()
        return torch.where(due, torch.where(self.rand() < 0.12, other, best), arm)


class Bandit(Learner):
    """Tries five price levels and sticks with what has paid best."""

    def start(self):
        self.arm = self.level_choice()
        self.worth = torch.full((*self.shape, len(LEVELS)), 0.05)

    def quote(self, v):
        return self.leaned(LEVELS[self.arm], v)

    def rethink(self, v, due):
        arm = self.arm[..., None]
        new = 0.7 * self.worth.gather(2, arm) + 0.3 * self.earned[..., None] / self.BLOCK
        self.worth = torch.where(due[..., None], self.worth.scatter(2, arm, new), self.worth)
        self.arm = self.explore(self.worth.argmax(-1), self.arm, due)


class Spsa(Learner):
    """Nudges its price both ways and follows whichever earned more."""

    def quote(self, v):
        return self.leaned(self.level + 0.08 * self.way, v)

    def rethink(self, v, due):
        second = due & (self.tick % (2 * self.BLOCK) == 0)
        step = 0.1 * self.way * torch.sign(self.earned - self.before)
        self.level = torch.where(second, (self.level + step).clamp(LOWEST, HIGHEST), self.level)
        self.way = torch.where(due, torch.where(second, self.coin(), -self.way), self.way)


class Volume(Rival):
    """Adjusts its price to win a target share of trades."""

    def quote(self, v):
        return self.leaned(self.level, v)

    def learn(self, v, profit):
        miss = 0.25 + 0.3 * self.mix - v.share
        self.level = (self.level - 0.02 * miss).clamp(LOWEST, HIGHEST)


class Rule(Rival):
    """The tuned formula, playing as a rival. The market sets `settings`."""

    settings: Tensor | None = None

    def quote(self, v):
        if self.settings is None:
            raise ValueError("the 'rule' rival needs rival_rule settings")
        q = tuned_rule(self.settings)(v)
        return torch.stack([q.ask, q.bid], -1)


# --- used only to check progress ---


class Wander(Rival):
    def setup(self):
        self.drift = torch.zeros(*self.shape, 2)

    def quote(self, v):
        return self.leaned(self.base[..., None] + self.drift, v)

    def learn(self, v, profit):
        self.drift = 0.98 * self.drift + 0.05 * self.randn(2)


class Lopsided(Rival):
    """Cheap on one side and dear on the other, swapping now and then."""

    def setup(self):
        self.flip = torch.ones(self.shape)

    def quote(self, v):
        cheap = SIDE * self.flip[..., None] > 0
        return self.leaned(torch.where(cheap, self.floor[..., None], self.ceiling[..., None]), v)

    def learn(self, v, profit):
        self.flip = torch.where(self.rand() < 0.02, -self.flip, self.flip)


class Periodic(Rival):
    def quote(self, v):
        wave = torch.sin(2 * torch.pi * self.tick / (20 + 60 * self.mix))
        return self.leaned(self.base + 0.25 * wave, v)

    def learn(self, v, profit):
        self.tick = self.tick + 1


class Panicker(Rival):
    """Calm and cheap when flat, wide and desperate once it holds more than one unit."""

    def quote(self, v):
        panic = self.ceiling[..., None] + SIDE * 0.4 * v.inv[..., None]
        return torch.where(v.inv[..., None].abs() <= 1, self.floor[..., None], panic)


class Copycat(Rival):
    """Repeats the best price from five steps ago, slightly cheaper."""

    def setup(self):
        self.seen = torch.full((*self.shape, 5, 2), 0.7)

    def quote(self, v):
        return (self.seen[:, :, 0] - 0.02).clamp(min=LOWEST)

    def learn(self, v, profit):
        self.seen = torch.cat([self.seen[:, :, 1:], v.best[:, :, None]], 2)


class Hillclimb(Learner):
    """Keeps moving its price one way until profit falls, then turns round."""

    def rethink(self, v, due):
        self.way = torch.where(due & (self.earned < self.before), -self.way, self.way)
        moved = (self.level + 0.08 * self.way).clamp(LOWEST, HIGHEST)
        self.level = torch.where(due, moved, self.level)


class Sleeper(Rival):
    """Wakes every 12 steps to undercut, then holds that price."""

    def setup(self):
        self.held = torch.full((*self.shape, 2), 0.7)

    def quote(self, v):
        return self.leaned(self.held, v)

    def learn(self, v, profit):
        awake = (self.tick % 12 == 0)[..., None]
        self.held = torch.where(awake, v.best - 0.02, self.held).clamp(min=LOWEST)
        self.tick = self.tick + 1


class Shy(Rival):
    """Steps back whenever trading turns one-sided."""

    def quote(self, v):
        busy = v.flow_fast.expand(self.shape).abs() > 0.45
        return self.leaned(torch.where(busy, self.ceiling + 0.4, self.floor + 0.1), v)


class Winstay(Rival):
    """Raises its price after winning a trade and cuts it after losing one."""

    def quote(self, v):
        return self.leaned(self.level, v)

    def learn(self, v, profit):
        won, any_trade = v.won.abs(), v.last_trade.abs()
        self.level = (self.level + 0.06 * won - 0.03 * (any_trade - won)).clamp(LOWEST, HIGHEST)


class Momentum(Rival):
    """Leans with the recent price trend."""

    def quote(self, v):
        trend = 0.25 * torch.tanh(v.ret_fast.expand(self.shape))
        return self.leaned(self.base, v) - SIDE * trend[..., None]


class Hoarder(Lopsided):
    """Wants to hold three units, long or short, and changes its mind now and then."""

    def quote(self, v):
        return self.base[..., None] + SIDE * (self.lean * (v.inv - 3 * self.flip))[..., None]


class Burst(Rival):
    """Cheap for three steps in every nine."""

    def quote(self, v):
        return self.leaned(torch.where(self.tick % 9 < 3, self.floor, self.ceiling), v)

    def learn(self, v, profit):
        self.tick = self.tick + 1


class Qlearn(Learner):
    """Q-learning over five price levels, knowing only whether rivals are cheap or dear."""

    def start(self):
        self.arm = self.level_choice()
        self.state = torch.zeros(self.shape, dtype=torch.long)
        self.table = torch.full((*self.shape, 2, len(LEVELS)), 0.05)

    def quote(self, v):
        return self.leaned(LEVELS[self.arm], v)

    def _row(self, state):
        return state[..., None, None].expand(*self.shape, 1, len(LEVELS))

    def rethink(self, v, due):
        cheap, arm = (v.best.mean(-1) < 0.5).long(), self.arm[..., None]
        ahead = self.table.gather(2, self._row(cheap))[:, :, 0].amax(-1)
        row = self.table.gather(2, self._row(self.state))[:, :, 0]
        target = (self.earned / self.BLOCK + 0.8 * ahead)[..., None]
        row = row.scatter(2, arm, 0.7 * row.gather(2, arm) + 0.3 * target)
        table = self.table.scatter(2, self._row(self.state), row[:, :, None])
        self.table = torch.where(due[..., None, None], table, self.table)
        self.state = torch.where(due, cheap, self.state)
        best = self.table.gather(2, self._row(cheap))[:, :, 0].argmax(-1)
        self.arm = self.explore(best, self.arm, due)


class Edgeworth(Rival):
    """Creeps up, then starts a 15-step price war after being beaten 10 times running."""

    def setup(self):
        self.war, self.losses = torch.zeros(self.shape), torch.zeros(self.shape)

    def quote(self, v):
        return self.leaned(torch.where(self.war > 0, self.floor * 0.8, self.level), v)

    def learn(self, v, profit):
        self.losses = torch.where(beaten(v), self.losses + 1, 0.0)
        start = (self.losses >= 10) & (self.war <= 0)
        self.war = torch.where(start, 15.0, (self.war - 1).clamp(min=0))
        self.level = torch.where(self.war > 0, self.floor, (self.level + 0.02).clamp(max=1.2))
        self.losses = torch.where(start, 0.0, self.losses)


RIVALS: dict[str, type[Rival]] = {
    c.__name__.lower(): c
    for c in (
        *(Static, Undercut, Match, Grudge, Generated, Bandit, Spsa, Volume, Rule),
        *(Wander, Lopsided, Periodic, Panicker, Copycat, Hillclimb),
        *(Sleeper, Shy, Winstay, Momentum, Hoarder, Burst, Qlearn, Edgeworth),
    )
}
TRAINING = ("static", "undercut", "match", "grudge", *["generated"] * 4, "bandit", "spsa", "volume", "rule")
DEVELOPMENT = tuple(name for name in RIVALS if name not in TRAINING)
