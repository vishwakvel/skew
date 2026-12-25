"""Hidden rivals, second set: written by an outsider, used once to test the finished maker."""

import torch

from skew.rivals import HIGHEST, LOWEST, Learner, Rival
from skew.views import CAP, SIDE


class Actuary(Rival):
    """Ignores rivals: prices the danger it measures, and leans harder and with the flow when prices move."""

    def setup(self):
        r = self.rand(5)
        self.load, self.per_move = 0.1 + 0.2 * r[..., 0], 0.05 + 0.15 * r[..., 1]
        self.per_impact, self.per_jump = 0.2 + 0.6 * r[..., 2], 0.2 + 0.8 * r[..., 3]
        self.read = 0.6 * r[..., 4]

    def quote(self, v):
        width = self.load + self.per_move * v.move + self.per_impact * v.impact + self.per_jump * v.jump_size
        lean = self.lean * v.move / 1.5 * v.inv - self.read * v.flow_slow
        return width.clamp(LOWEST, 2)[..., None] + SIDE * lean[..., None]


class Breakeven(Rival):
    """Remembers what it paid: grabs any profit quickly, but refuses to close a position at a loss."""

    def setup(self):
        self.entry = torch.zeros(self.shape)  # average price paid, measured from the current mid
        self.patience = 1 + 0.8 * self.rand()  # the dearest closing price it will show

    def quote(self, v):
        wanted = (torch.sign(v.inv) * self.entry + self.edge)[..., None]
        closing = torch.minimum(torch.maximum(wanted, self.floor[..., None]), self.patience[..., None])
        return torch.where(SIDE * v.inv[..., None] < 0, closing, self.leaned(self.base, v))

    def learn(self, v, profit):
        before, after = (v.inv + v.won).abs(), v.inv.abs()
        paid = torch.where(v.won > 0, v.mine[..., 0], -v.mine[..., 1])
        average = (self.entry * before + paid) / after.clamp(min=1)
        entry = torch.where(after > before, average, self.entry) - v.last_move
        self.entry = torch.where(after == 0, 0.0, entry)


class Daytrader(Rival):
    """Must go home flat: leans harder and takes less new risk as the end of its own day approaches."""

    def setup(self):
        self.day = 40 + (60 * self.rand()).floor()
        self.calm, self.rush = 0.5 + 0.3 * self.rand(), 2 + 4 * self.rand()

    def quote(self, v):
        late = ((self.tick % self.day / self.day - self.calm) / (1 - self.calm)).clamp(min=0)
        lean = self.lean * (1 + self.rush * late) * v.inv
        return ((self.base + 0.3 * late)[..., None] + SIDE * lean[..., None]).clamp(-0.1, 2.5)

    def learn(self, v, profit):
        self.tick = self.tick + 1


class Council(Rival):
    """Learner: five advisers with different pricing styles; it trusts those whose advice has paid."""

    ADVISERS, BLOCK, EXPLORE = 5, 8, 0.1

    def setup(self):
        self.bias = 0.12 * self.randn(self.ADVISERS)
        self.speed = 0.15 + 0.35 * self.rand()
        self.trust = torch.zeros(*self.shape, self.ADVISERS)
        self.earned, self.usual = torch.zeros(self.shape), torch.full(self.shape, 0.4)
        self.chosen = (self.ADVISERS * self.rand()).long()
        self.chance = torch.full(self.shape, 1 / self.ADVISERS)  # how likely that choice was

    def quote(self, v):
        flat = self.base[..., None].expand_as(v.best)
        risk = (0.25 + 0.25 * v.move[..., None]).clamp(max=1.4).expand_as(v.best)
        flow = flat - SIDE * 0.5 * v.flow_fast[..., None]
        advice = torch.stack([flat, risk, flow, v.best, 0.5 + 0.5 * v.best_slow])
        picked = advice.gather(0, self.chosen[None, ..., None].expand(1, -1, -1, 2))[0]
        bias = self.bias.gather(2, self.chosen[..., None])
        return self.leaned((picked + bias).clamp(LOWEST, 1.6), v)

    def learn(self, v, profit):
        self.earned, self.tick = self.earned + profit, self.tick + 1
        due = self.tick % self.BLOCK == 0
        # rarely heard advisers count for more, so that all are judged fairly
        step = (self.speed * (self.earned - self.usual) / self.chance).clamp(-1.5, 1.5)
        moved = self.trust.scatter_add(2, self.chosen[..., None], step[..., None])
        moved = (moved - moved.mean(-1, keepdim=True)).clamp(-4, 4)
        self.trust = torch.where(due[..., None], moved, self.trust)
        chances = (1 - self.EXPLORE) * self.trust.softmax(-1) + self.EXPLORE / self.ADVISERS
        drawn = (self.rand(1) >= chances.cumsum(-1)).sum(-1).clamp(max=self.ADVISERS - 1)
        self.chosen = torch.where(due, drawn, self.chosen)
        self.chance = torch.where(due, chances.gather(2, drawn[..., None])[..., 0], self.chance)
        self.usual = torch.where(due, 0.9 * self.usual + 0.1 * self.earned, self.usual)
        self.earned = torch.where(due, 0.0, self.earned)


class Surveyor(Rival):
    """Learner: fits a curve of profit against its own price, test by test, and quotes near the peak."""

    MIDDLE, SCALE, NOISE = 0.7, 0.3, 0.1

    def setup(self):
        guess = (self.level - self.MIDDLE) / self.SCALE
        bend = 0.02 + 0.03 * self.rand()
        self.curve = torch.stack([0.1 - bend * guess**2, 2 * bend * guess, -bend], -1)
        self.doubt = 0.004 * torch.eye(3).expand(*self.shape, 3, 3)
        self.spread, self.forget = 0.08 + 0.08 * self.rand(), 1e-5 * (1 + 4 * self.rand())
        self.trial = self.randn()

    def _price(self):
        peak = self.curve[..., 1] / (-2 * self.curve[..., 2]).clamp(min=0.03)
        return (self.MIDDLE + self.SCALE * peak).clamp(LOWEST + 0.1, HIGHEST) + self.spread * self.trial

    def quote(self, v):
        return self.leaned(self._price().clamp(min=LOWEST), v)

    def learn(self, v, profit):
        x = (self._price().clamp(min=LOWEST) - self.MIDDLE) / self.SCALE
        seen = torch.stack([torch.ones_like(x), x, x**2], -1)
        doubt = (self.doubt @ seen[..., None])[..., 0]
        gain = doubt / (self.NOISE + (doubt * seen).sum(-1, keepdim=True))
        surprise = profit - (self.curve * seen).sum(-1)
        self.curve = self.curve + gain * surprise[..., None]
        shrunk = self.doubt - gain[..., None] * doubt[..., None, :]
        self.doubt = shrunk + self.forget[..., None, None] * torch.eye(3)
        self.trial = self.randn()


class Satisficer(Learner):
    """Learner: keeps any price that earns what it hoped for, else tries a fresh one; hopes follow results."""

    def start(self):
        self.hope, self.adapt = 0.2 + 0.8 * self.rand(), 0.1 + 0.3 * self.rand()
        # clocks start mid-block, so the part already gone counts as having met its hopes
        self.earned = self.hope * ((self.tick - 1) % self.BLOCK) / self.BLOCK

    def rethink(self, v, due):
        fresh = LOWEST + (HIGHEST - LOWEST) * self.rand()
        self.level = torch.where(due & (self.earned < self.hope), fresh, self.level)
        hope = self.hope + self.adapt * (self.earned - self.hope)
        self.hope = torch.where(due, hope.clamp(min=0.05), self.hope)


class Recall(Rival):
    """Generator: six remembered situations, each with its own prices; blends those most like the present."""

    CASES = 6

    def setup(self):
        self.cases = self.randn(self.CASES, 8)
        self.size = (self.cases**2).sum(-1)
        self.focus = 0.4 + 1.6 * self.rand(1)
        middle = 0.2 + 1.0 * self.rand(self.CASES, 1)
        self.prices = (middle + 0.15 * self.randn(self.CASES, 2)).clamp(min=LOWEST)

    def quote(self, v):
        public = [3 * v.flow_fast, 4 * v.flow_slow, 2 * v.ret_fast, 2 * (v.move - 1.5)]
        now = [v.inv / 2, 2 * v.won, 4 * (v.best.mean(-1) - 0.7), 5 * (v.share - 0.3)]
        now = torch.stack([*now, *(x.expand(self.shape) for x in public)], -1).clamp(-2, 2)
        # minus the squared distance to each case, without the part that all cases share
        near = 2 * (self.cases @ now[..., None])[..., 0] - self.size
        alike = (self.focus * near).softmax(-1)
        return self.leaned((alike[..., None, :] @ self.prices)[..., 0, :], v)


class Program(Rival):
    """Generator: a random three-line program that combines random facts with random operations."""

    LINES, FACTS, OPS = 3, 9, 4

    def setup(self):
        self.facts = (self.FACTS * self.rand(self.LINES + 1)).long()
        ops = (self.OPS * self.rand(self.LINES)).long().movedim(-1, 0)[..., None].expand(-1, -1, -1, 2)
        self.uses = torch.stack([ops == op for op in range(self.OPS)])  # [operation, line, games, slots, 2]
        self.scale = self.coin()[..., None] * (0.5 + self.rand(self.LINES + 1))
        self.swing = 0.2 + 0.4 * self.rand(1)

    def quote(self, v):
        both = [5 * (v.best - 0.7), 5 * (v.best_fast - v.best_slow), 5 * (v.mine_slow - v.best_slow)]
        sided = [v.inv / (CAP / 2), 3 * v.flow_fast, 4 * v.ret_slow, v.last_move]
        plain = [2 * (v.move - 1.5), 5 * (v.share - 0.3)]
        both += [SIDE * x.expand(self.shape)[..., None] for x in sided]
        both += [x.expand(self.shape)[..., None].expand_as(v.best) for x in plain]
        pick = self.facts.movedim(-1, 0)[..., None].expand(-1, -1, -1, 2)
        scale = self.scale.movedim(-1, 0)[..., None]
        inputs = (torch.stack(both).gather(0, pick) * scale).clamp(-3, 3).unbind(0)
        x = inputs[0]
        for line, y in enumerate(inputs[1:]):
            results = [x + y, torch.minimum(x, y), x * y, torch.where(y > 0, x, -0.5 * x)]
            x = results[0]
            for op in range(1, self.OPS):
                x = torch.where(self.uses[op][line], results[op], x)
        return self.leaned((self.base[..., None] + self.swing * torch.tanh(x)).clamp(min=LOWEST), v)


HIDDEN: dict[str, type[Rival]] = {
    c.__name__.lower(): c
    for c in (Actuary, Breakeven, Daytrader, Council, Surveyor, Satisficer, Recall, Program)
}
