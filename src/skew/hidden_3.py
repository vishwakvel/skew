"""Hidden rivals, third set: written by an outsider, used once to test the finished maker."""

import torch

from skew.rivals import HIGHEST, LOWEST, Rival
from skew.views import CAP, SIDE


class Gridbot(Rival):
    """Sells one step above its last trade and buys one step below; starts a new grid if left behind."""

    def setup(self):
        self.step, self.reach = 0.3 + 0.6 * self.rand(), 1.5 + 3 * self.rand()
        self.gap = torch.zeros(self.shape)  # how far the mid is above the centre of the grid

    def quote(self, v):
        price = self.step[..., None] + SIDE * self.gap[..., None]
        return torch.minimum(torch.maximum(price, self.floor[..., None]), self.ceiling[..., None] + 0.5)

    def learn(self, v, profit):
        traded_at = torch.where(v.won > 0, v.mine[..., 0], -v.mine[..., 1])
        gap = torch.where(v.won != 0, -traded_at, self.gap) + v.last_move
        self.gap = torch.where(gap.abs() > self.reach, 0.0, gap)


class Cherrypicker(Rival):
    """Undercuts only where the others are dear; where they are cheap it steps back and lets them have it."""

    def setup(self):
        self.bar, self.retreat = 0.35 + 0.45 * self.rand(), 0.2 + 0.5 * self.rand()

    def quote(self, v):
        cheaper = v.best - self.edge[..., None]
        price = torch.where(cheaper >= self.bar[..., None], cheaper, v.best + self.retreat[..., None])
        return self.leaned(price, v)


class Forecaster(Rival):
    """Learns online to predict the next price move from trades and trends, and leans with its forecast."""

    def setup(self):
        self.weights, self.seen = 0.1 * self.randn(5), torch.zeros(*self.shape, 5)
        self.speed, self.trust = 0.005 + 0.025 * self.rand(), 0.4 + 0.6 * self.rand()

    def quote(self, v):
        forecast = self.trust * (self.weights * self.seen).sum(-1)
        return self.leaned(self.base, v) - SIDE * forecast.clamp(-0.5, 0.5)[..., None]

    def learn(self, v, profit):
        surprise = v.last_move.clamp(-5, 5) - (self.weights * self.seen).sum(-1)
        size = 1 + (self.seen**2).sum(-1)
        self.weights = self.weights + (self.speed * surprise / size)[..., None] * self.seen
        facts = [2 * v.flow_fast, 4 * v.flow_slow, v.ret_fast, v.last_move / 1.5, v.last_trade]
        self.seen = torch.stack([x.expand(self.shape) for x in facts], -1).clamp(-3, 3)


class Regretful(Rival):
    """Learner: regret matching. Drifts to the prices it wishes it had used in recent trades."""

    PRICES = torch.linspace(0.25, 1.25, 6)

    def setup(self):
        self.regret = torch.zeros(*self.shape, len(self.PRICES))
        self.arm = (len(self.PRICES) * self.rand()).long()
        self.restless, self.memory = 0.1 + 0.3 * self.rand(), 0.95 + 0.045 * self.rand(1)
        self.bias = 0.1 * (self.rand() - 0.5)

    def quote(self, v):
        return self.leaned(self.PRICES[self.arm] + self.bias, v)

    def learn(self, v, profit):
        to_beat = torch.where(v.last_trade > 0, v.best[..., 0], v.best[..., 1])[..., None]
        would_win = torch.sigmoid(8 * (to_beat - self.PRICES)) * v.last_trade.abs()[..., None]
        imagined = would_win * (self.PRICES - 0.15)
        self.regret = self.memory * self.regret + imagined - profit[..., None]
        wish = self.regret.clamp(min=0).cumsum(-1)
        total = wish[..., -1:]
        drawn = (self.rand(1) * total >= wish).sum(-1).clamp(max=len(self.PRICES) - 1)
        moves = (self.rand() < self.restless) & (total[..., 0] > 0)
        self.arm = torch.where(moves, drawn, self.arm)


class Stockkeeper(Rival):
    """Learner: learns what each inventory level is worth to it, and charges for the change a trade makes."""

    def setup(self):
        held = torch.arange(-CAP, CAP + 1)
        self.worth = -0.5 * self.lean[..., None] * held**2
        self.speed, self.fear = 0.01 + 0.03 * self.rand(), 0.005 + 0.02 * self.rand()
        self.held, self.usual = torch.zeros(self.shape), torch.zeros(self.shape)

    def _worth(self, inv):
        return self.worth.gather(2, (inv.clamp(-CAP, CAP) + CAP).long()[..., None])[..., 0]

    def quote(self, v):
        after = torch.stack([self._worth(v.inv - 1), self._worth(v.inv + 1)], -1)
        return (self.base[..., None] + self._worth(v.inv)[..., None] - after).clamp(0, 2)

    def learn(self, v, profit):
        gain = (profit + v.inv * v.last_move).clamp(-3, 3) - self.fear * v.inv**2
        surprise = gain - self.usual + 0.95 * self._worth(v.inv) - self._worth(self.held)
        where = (self.held + CAP).long()[..., None]
        self.worth = self.worth.scatter_add(2, where, (self.speed * surprise)[..., None])
        self.usual = self.usual + 0.02 * (gain - self.usual)
        self.held = v.inv.clone()


class Fairweather(Rival):
    """Learner: sorts markets into four kinds of weather, and trades keenly only in those that have paid."""

    HOPE = 0.2  # what it expects of weather it has not traded in for a while

    def setup(self):
        self.rough, self.windy = 1 + 0.8 * self.rand(), 0.08 + 0.2 * self.rand()
        self.speed, self.keen = 0.05 + 0.1 * self.rand(), 4 + 6 * self.rand()
        self.worth = self.HOPE + 0.15 * self.randn(4)
        self.kind = torch.zeros(*self.shape, 1, dtype=torch.long)

    def quote(self, v):
        self.kind = (2 * (v.move > self.rough) + (v.flow_slow.abs() > self.windy).long())[..., None]
        appetite = torch.sigmoid(self.keen * self.worth.gather(2, self.kind)[..., 0])
        return self.leaned(self.ceiling + 0.3 - (self.ceiling + 0.3 - self.floor) * appetite, v)

    def learn(self, v, profit):
        gain = (profit - v.won * v.last_move).clamp(-2, 2)  # the price rising after a sale is a cost
        step = self.speed * v.won.abs() * (gain - self.worth.gather(2, self.kind)[..., 0])
        rested = self.worth + 0.005 * (self.HOPE - self.worth)
        self.worth = rested.scatter_add(2, self.kind, step[..., None])


class Melody(Rival):
    """Generator: a random tune of up to twelve pairs of prices, looped; a trade may move its place."""

    BEATS = 12

    def setup(self):
        middle = 0.3 + 0.7 * self.rand(1, 1)
        self.notes = (middle + 0.25 * self.randn(self.BEATS, 2)).clamp(LOWEST, HIGHEST + 0.2)
        self.length = 4 + ((self.BEATS - 3) * self.rand()).floor()
        self.hold = 1 + (7 * self.rand()).floor()  # steps per note
        self.jumps = self.rand(2) < 0.5  # whether it moves after a sale, and after a purchase
        self.target = (self.length[..., None] * self.rand(2)).floor()  # and to which note

    def quote(self, v):
        beat = (self.tick // self.hold % self.length).long()[..., None, None]
        return self.leaned(self.notes.gather(2, beat.expand(-1, -1, 1, 2))[:, :, 0], v)

    def learn(self, v, profit):
        traded = torch.stack([v.won > 0, v.won < 0], -1) & self.jumps
        place = torch.where(traded, self.target * self.hold[..., None], 0.0).sum(-1)
        self.tick = torch.where(traded.any(-1), place, self.tick + 1)


class Reflex(Rival):
    """Generator: every event kicks its width and its skew by random amounts that fade at random speeds."""

    EVENTS = 6

    def setup(self):
        self.fade = 0.3 + 0.67 * self.rand(self.EVENTS)
        self.widen, self.tilt = 0.7 * self.randn(self.EVENTS), 0.7 * self.randn(self.EVENTS)
        self.swing = 0.15 + 0.35 * self.rand(2)
        self.size, self.sign = torch.zeros(*self.shape, self.EVENTS), torch.zeros(*self.shape, self.EVENTS)

    def quote(self, v):
        width = self.base + self.swing[..., 0] * torch.tanh((self.widen * self.size).sum(-1))
        tilt = self.swing[..., 1] * torch.tanh((self.tilt * self.sign).sum(-1))
        return self.leaned((width[..., None] + SIDE * tilt[..., None]).clamp(min=LOWEST), v)

    def learn(self, v, profit):
        """Events: own trade, another's trade, price move, jump, rivals changing price, rivals lopsided."""
        cut, uneven = (v.best - v.best_fast).mean(-1), v.best[..., 0] - v.best[..., 1]
        events = [v.won, v.last_trade - v.won, v.last_move / 2, v.last_jump, 4 * cut, 2 * uneven]
        kick = torch.stack([x.expand(self.shape) for x in events], -1).clamp(-2, 2)
        self.sign, self.size = self.fade * self.sign + kick, self.fade * self.size + kick.abs()


HIDDEN: dict[str, type[Rival]] = {
    c.__name__.lower(): c
    for c in (Gridbot, Cherrypicker, Forecaster, Regretful, Stockkeeper, Fairweather, Melody, Reflex)
}
