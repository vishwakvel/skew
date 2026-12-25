"""Hidden rivals: written by an outsider, used once to test the finished maker."""

import torch
from torch.nn.functional import softplus

from skew.rivals import HIGHEST, LOWEST, Rival, beaten
from skew.views import CAP, SIDE


class Laggard(Rival):
    """Slow to update its idea of the price, so after a move one side is cheap and the other dear."""

    def setup(self):
        self.gap = torch.zeros(self.shape)
        self.missed, self.fade = 0.05 + 0.2 * self.rand(), 0.3 + 0.5 * self.rand()

    def quote(self, v):
        return (self.leaned(self.base, v) + SIDE * self.gap[..., None]).clamp(min=0.05)

    def learn(self, v, profit):
        self.gap = (self.fade * (self.gap + self.missed * v.last_move)).clamp(-0.5, 0.5)


class Unwinder(Rival):
    """Trades calmly until its book is full, then sells it all off before going back to normal."""

    def setup(self):
        self.limit = 2 + (3 * self.rand()).floor()
        self.closing = torch.zeros(self.shape)  # +1 selling off a long book, -1 buying back a short one

    def quote(self, v):
        reduces = SIDE * self.closing[..., None] < 0
        dump = torch.where(reduces, self.floor[..., None], self.ceiling[..., None] + 0.3)
        return torch.where(self.closing[..., None] == 0, self.leaned(self.base, v), dump)

    def learn(self, v, profit):
        still = torch.where(v.inv * self.closing > 0, self.closing, 0.0)
        self.closing = torch.where(v.inv.abs() >= self.limit, torch.sign(v.inv), still)


class Drawdown(Rival):
    """Marks its book to market and gets wider and more careful the further it is below its peak."""

    def setup(self):
        self.wealth, self.peak = torch.zeros(self.shape), torch.zeros(self.shape)
        self.limit, self.scare = 6 + 14 * self.rand(), 0.3 + 0.6 * self.rand()

    def quote(self, v):
        fear = ((self.peak - self.wealth) / self.limit).clamp(0, 1)
        lean = self.lean * (1 + 2 * fear) * v.inv
        return (self.floor + 0.1 + self.scare * fear)[..., None] + SIDE * lean[..., None]

    def learn(self, v, profit):
        self.wealth = self.wealth + profit + v.inv * v.last_move
        faded = self.wealth + 0.99 * (self.peak - self.wealth)  # old losses are slowly forgotten
        self.peak = torch.maximum(faded, self.wealth)


class Replier(Rival):
    """Learns how its price against the best rival wins trades, and what trades cost, then optimises."""

    def setup(self):
        self.appeal, self.slope = -2 + self.rand(), 3 + 5 * self.rand()
        self.cost, self.speed = 0.1 + 0.2 * self.rand(), 0.05 + 0.1 * self.rand()
        self.probe = 0.06 * self.randn(2)

    def quote(self, v):
        expected = self.mix[..., None] * v.best + (1 - self.mix[..., None]) * v.best_fast
        # The best d for (d - cost) * sigmoid(appeal - slope * (d - expected)) is cost + (1 + y) / slope,
        # where y + log(y) = x. Two Newton steps from softplus(x) are accurate enough.
        slope, cost = self.slope[..., None], self.cost[..., None]
        x = self.appeal[..., None] + slope * (expected - cost) - 1
        y = softplus(x)
        for _ in range(2):
            y = y * (1 + x - y.log()) / (1 + y)
        choice = (cost + (1 + y) / slope).clamp(LOWEST, 1.4)
        return self.leaned(choice + self.probe, v)

    def learn(self, v, profit):
        gap = (v.mine - v.best).clamp(-1, 1)
        hit = (v.won[..., None] * SIDE < 0).to(gap.dtype)
        miss = hit - torch.sigmoid(self.appeal[..., None] - self.slope[..., None] * gap)
        self.appeal = (self.appeal + self.speed * miss.sum(-1)).clamp(-5, 2)
        self.slope = (self.slope - 10 * self.speed * (miss * gap).sum(-1)).clamp(1, 12)
        against = v.won * v.last_move - self.cost  # the price rising after a sale is a cost
        self.cost = (self.cost + 0.03 * v.won.abs() * against).clamp(0, 0.6)
        self.probe = 0.06 * self.randn(2)


class Gradient(Rival):
    """Policy gradient: a linear pricing rule with random trials, reinforced by what they earned."""

    def setup(self):
        self.weights = torch.stack([self.base, 0.6 * self.mix, 6 * self.lean, 0.3 * (self.rand() - 0.5)], -1)
        self.size, self.speed = 0.08 + 0.08 * self.rand(), 0.02 + 0.04 * self.rand()
        self.usual, self.trial = torch.zeros(self.shape), self.randn(2)
        self.seen = torch.zeros(*self.shape, 2, 4)

    def quote(self, v):
        inv, flow = SIDE * v.inv[..., None] / CAP, SIDE * v.flow_slow.expand(self.shape)[..., None]
        self.seen = torch.stack([torch.ones_like(v.best), v.best_fast - 0.6, inv, flow], -1)
        centre = (self.seen @ self.weights[..., None])[..., 0]
        return (centre + self.size[..., None] * self.trial).clamp(0.05, 2)

    def learn(self, v, profit):
        gain = profit - 0.005 * v.inv**2
        push = (self.trial[..., None] * self.seen).sum(-2)
        step = (self.speed * (gain - self.usual))[..., None] * push
        self.weights = (self.weights + step.clamp(-0.1, 0.1)).clamp(-1.2, 1.2)
        self.usual = self.usual + 0.05 * (gain - self.usual)
        self.trial = self.randn(2)


class Breeder(Rival):
    """Tries four strategies in turn, then replaces the worst with a mutated copy of the best."""

    TURN, HERD = 6, 4
    LOW, HIGH = torch.tensor([LOWEST, 0.02, 0.0]), torch.tensor([HIGHEST, 0.15, 0.9])
    MUTATION = torch.tensor([0.12, 0.02, 0.15])

    def setup(self):
        self.genes = self.LOW + (self.HIGH - self.LOW) * self.rand(self.HERD, 3)  # distance, lean, follow
        self.score = torch.zeros(*self.shape, self.HERD)

    def _turn(self):
        return (self.tick // self.TURN % self.HERD).long()[..., None]

    def _pick(self, which):
        return self.genes.gather(2, which[..., None].expand(-1, -1, -1, 3))

    def quote(self, v):
        distance, lean, follow = self._pick(self._turn())[:, :, 0, :, None].unbind(2)
        price = distance + follow * (v.best_slow - 0.6) + SIDE * lean * v.inv[..., None]
        return price.clamp(min=0)

    def learn(self, v, profit):
        self.score = self.score.scatter_add(2, self._turn(), profit[..., None])
        self.tick = self.tick + 1
        due = (self.tick % (self.TURN * self.HERD) == 0)[..., None]
        best, worst = self.score.argmax(-1, keepdim=True), self.score.argmin(-1, keepdim=True)
        child = (self._pick(best) + self.MUTATION * self.randn(1, 3)).clamp(self.LOW, self.HIGH)
        bred = self.genes.scatter(2, worst[..., None].expand(-1, -1, -1, 3), child)
        self.genes = torch.where(due[..., None], bred, self.genes)
        self.score = torch.where(due, 0.0, self.score)


class Tree(Rival):
    """Generator: a random decision tree, three questions deep, with its own prices at every leaf."""

    def setup(self):
        self.asks = (8 * self.rand(7)).long()  # which fact each of the seven questions is about
        self.cut = 0.6 * self.randn(7)
        self.leaf = (self.base[..., None, None] + 0.35 * self.randn(8, 2)).clamp(LOWEST, 1.6)

    def quote(self, v):
        public = [3 * v.flow_fast, 4 * v.flow_slow, 2 * v.ret_fast, v.last_move]
        facts = [v.inv / 2, 4 * (v.best_fast.mean(-1) - 0.7), 4 * (v.best[..., 0] - v.best[..., 1])]
        facts += [5 * (v.share - 0.3), *(x.expand(self.shape) for x in public)]
        yes = (torch.stack(facts, -1).gather(2, self.asks) > self.cut).long()
        node = torch.zeros(*self.shape, 1, dtype=torch.long)
        for _ in range(3):
            node = 2 * node + 1 + yes.gather(2, node)
        return self.leaned(self.leaf.gather(2, (node - 7)[..., None].expand(-1, -1, 1, 2))[:, :, 0], v)


class Automaton(Rival):
    """Generator: a random machine with five moods, each with its own prices, switched by events."""

    MOODS, EVENTS = 5, 5

    def setup(self):
        table = (self.MOODS * self.rand(self.MOODS, self.EVENTS)).long()
        # quiet events (0 and 1) mostly leave the mood alone
        stay = (self.rand(self.MOODS, self.EVENTS) < 0.7) & (torch.arange(self.EVENTS) < 2)
        self.table = torch.where(stay, torch.arange(self.MOODS)[:, None], table).flatten(2)
        middle = 0.25 + 0.85 * self.rand(self.MOODS, 1)
        self.prices = (middle + 0.12 * self.randn(self.MOODS, 2)).clamp(min=LOWEST)
        self.mood = (self.MOODS * self.rand()).long()

    def quote(self, v):
        return self.leaned(self.prices.gather(2, self.mood[..., None, None].expand(-1, -1, 1, 2))[:, :, 0], v)

    def learn(self, v, profit):
        """Events: 0 quiet, 1 quiet but beaten on price, 2 someone else traded, 3 sold, 4 bought."""
        event = torch.where(v.last_trade != 0, 2, beaten(v).long())
        event = torch.where(v.won > 0, 3, torch.where(v.won < 0, 4, event))
        self.mood = self.table.gather(2, (self.EVENTS * self.mood + event)[..., None])[..., 0]


HIDDEN: dict[str, type[Rival]] = {
    c.__name__.lower(): c
    for c in (Laggard, Unwinder, Drawdown, Replier, Gradient, Breeder, Tree, Automaton)
}
