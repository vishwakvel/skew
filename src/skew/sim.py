"""A simulated dealer market: thousands of independent games, played side by side.

Slot 0 is our maker and slots 1 to 3 are rivals. `step` returns the *expected* reward given the
quotes, which is far less noisy than real cash and has the same mean; `realised` keeps the real
books, so the two can be checked against each other.
"""

import json
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.functional import logsigmoid, one_hot

from skew.data import CONFIGS
from skew.rivals import RIVALS
from skew.views import CAP, Quote, View

DEALERS = 4
HEDGE_COST = 0.7
LOWEST_QUOTE = -0.3  # rivals may give away this much per trade, and no more
WIDE = 1.5  # what "no other dealer is quoting" looks like
MARKETS = CONFIGS / "markets_train.json"


def _keep(old: Tensor, new: Tensor, weight: float) -> Tensor:
    return (1 - weight) * old + weight * new


class Market:
    def __init__(
        self,
        games: int,
        rivals: Sequence[str],
        seed: int,
        markets: Path = MARKETS,
        n_rivals: int | None = None,
        skill: float | None = None,
        rival_rule: Tensor | None = None,
        jitter: float = 0.3,
        copies: int = 1,
        hard: float = 0.0,
    ):
        """With `copies`, the first games/copies games are repeated, luck included, so that
        different makers can be compared on identical games. `hard` is the share of games whose
        price jumps are up to 3.5 times as large as on the coin they come from."""
        if games % copies:
            raise ValueError("games must divide evenly into copies")
        self.copies = copies
        self.games, self.gen = games, torch.Generator().manual_seed(seed)
        self._draw_settings(markets, skill, jitter, hard)
        self._seat_rivals(rivals, seed, n_rivals, rival_rule)
        zero, both = torch.zeros(games), torch.full((games, DEALERS, 2), 0.7)
        self.inv = torch.zeros(games, DEALERS)
        self.won, self.share = torch.zeros(games, DEALERS), torch.full((games, DEALERS), 0.3)
        self.mine = self.mine_slow = self.best = self.best_fast = self.best_slow = both
        self.flow_fast = self.flow_slow = self.ret_fast = self.ret_slow = zero
        self.last_trade = self.last_move = self.last_jump = self.impact_seen = zero
        self.move_seen, self.jump_seen = zero + 1.5, zero + 0.1
        self.cash = self.mid = self.charges = self.logp = self.picked = zero
        self.guest = None
        self.guest_seat = torch.zeros(games, dtype=torch.bool)

    # --- setting up ---

    def rand(self, *shape: int) -> Tensor:
        return self._repeat(torch.rand(self.games // self.copies, *shape, generator=self.gen))

    def _repeat(self, x: Tensor) -> Tensor:
        return x.repeat(self.copies, *[1] * (x.ndim - 1)) if self.copies > 1 else x

    def _draw_settings(self, markets: Path, skill: float | None, jitter: float, hard: float) -> None:
        coins = list(json.loads(markets.read_text()).values())
        names = ("impact", "one_sided", "persist", "drift", "vol", "push")
        table = torch.tensor([[c[k] for k in names] for c in coins])
        jumps = [torch.tensor(c["pickoffs"]) for c in coins]
        counts = torch.tensor([len(j) for j in jumps])
        starts = counts.cumsum(0) - counts
        self.coin = which = (self.rand() * len(coins)).long()
        shake = 1 + jitter * (2 * self.rand(5) - 1)
        self.impact, one_sided, persist, self.drift, self.vol, self.push = (table[which]).unbind(1)
        self.impact, self.drift, self.vol = (
            x * shake[:, k] for k, x in ((0, self.impact), (3, self.drift), (4, self.vol))
        )
        self.one_sided = (one_sided * shake[:, 1]).clamp(max=0.9)
        self.persist = 1 - (1 - persist) * shake[:, 2]
        row = starts[which] + (self.rand() * counts[which]).long()
        chance, self.jump_start, self.jump_size = torch.cat(jumps)[row].unbind(1)
        u = self.rand()
        self.jump_chance = chance * (u**3 if skill is None else skill)
        if hard:
            larger = torch.where(self.rand() < hard, 1 + 2.5 * self.rand(), 1.0)
            self.jump_size, self.push = self.jump_size * larger, self.push * larger
        # Public trades cannot reveal these, so they are drawn from wide ranges.
        self.arrive = 0.5 + 0.4 * self.rand()
        self.picky = 4 + 8 * self.rand()
        self.leave = torch.exp(-self.picky * (0.9 + 0.6 * self.rand()))
        # measured price moves include jumps, so the noise is what they leave over
        a, b = self.jump_start + self.push, self.jump_size
        jumpy = 2 * self.jump_chance * (a**2 + 2 * a * b + 2 * b**2)
        self.noise = (self.vol**2 - jumpy).clamp(min=0.04).sqrt()
        self.charge = 0.003 + 0.004 * self.vol**2 / 2.7
        self.informed = torch.where(self.rand() < 0.5, 1.0, -1.0)  # +1: buyers know it will rise

    def _seat_rivals(self, rivals, seed, n_rivals, rival_rule) -> None:
        slots = DEALERS - 1
        names = sorted(set(rivals))
        pool = torch.tensor([names.index(r) for r in rivals])
        kind = pool[(self.rand(slots) * len(pool)).long()]
        u = self.rand()
        n = (
            1 + (u > 0.4).long() + (u > 0.7).long()
            if n_rivals is None
            else torch.full((self.games,), n_rivals)
        )
        here = torch.arange(slots) < n[:, None]
        self.present = torch.cat([torch.ones(self.games, 1, dtype=torch.bool), here], 1)
        self.rivals = []
        for i, name in enumerate(names):
            # each type gets its own random stream, so types never disturb each other
            gen = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
            rival = RIVALS[name](self.games, slots, gen, self.copies)
            if name == "rule":
                rival.settings = rival_rule
            self.rivals.append((kind == i, rival))

    def seat_guest(self, maker: Callable[[View], Quote], where: Tensor) -> None:
        """Give slot 1 to any maker in some games. Call this before the first step. A guest cannot
        switch off, and like all rivals it is never picked off."""
        self.guest, self.guest_seat = maker, where
        first = torch.zeros_like(self.present[:, 1:])
        first[:, 0] = where
        self.rivals = [(seats & ~first, rival) for seats, rival in self.rivals]
        self.present = torch.cat([self.present[:, :1], self.present[:, 1:] | first], 1)

    # --- playing ---

    def view(self, slot: int | slice = 0) -> View:
        """What the dealer in `slot` can see. A slice gives several dealers at once."""
        own = lambda x: x[:, slot]
        all_see = (lambda x: x) if isinstance(slot, int) else (lambda x: x[:, None])
        return View(
            inv=own(self.inv),
            mine=own(self.mine),
            mine_slow=own(self.mine_slow),
            best=own(self.best),
            best_fast=own(self.best_fast),
            best_slow=own(self.best_slow),
            won=own(self.won),
            share=own(self.share),
            last_trade=all_see(self.last_trade),
            flow_fast=all_see(self.flow_fast),
            flow_slow=all_see(self.flow_slow),
            ret_fast=all_see(self.ret_fast),
            ret_slow=all_see(self.ret_slow),
            last_move=all_see(self.last_move),
            move=all_see(self.move_seen),
            impact=all_see(self.impact_seen),
            jump_size=all_see(self.jump_seen),
            last_jump=all_see(self.last_jump),
        )

    def _rival_quotes(self) -> Tensor:
        view, quotes = self.view(slice(1, None)), torch.full((self.games, DEALERS - 1, 2), 4.0)
        for seats, rival in self.rivals:
            quotes = torch.where(seats[..., None], rival.quote(view), quotes)
        if self.guest is not None:
            q = self.guest(self.view(1))
            guest = torch.where(self.guest_seat[:, None], torch.stack([q.ask, q.bid], 1), quotes[:, 0])
            quotes = torch.cat([guest[:, None], quotes[:, 1:]], 1)
        return quotes.clamp(LOWEST_QUOTE, 4)

    def _decide(self, logit: Tensor, possible: Tensor | bool = True) -> Tensor:
        """Sample a yes/no choice and add its log-probability."""
        yes = self.rand() < torch.sigmoid(logit)
        chance = torch.where(yes, logsigmoid(logit), logsigmoid(-logit))
        possible = torch.as_tensor(possible).expand(self.games)
        self.logp = self.logp + torch.where(possible, chance, 0.0)
        return yes & possible

    def step(self, q: Quote) -> Tensor:
        ours = torch.stack([q.ask, q.bid], 1)
        if not all(torch.isfinite(x).all() for x in (ours, q.hedge, q.ask_off, q.bid_off)):
            raise ValueError("a quote is not a number")
        ours = ours.clamp(-1, 4)
        quotes = torch.cat([ours[:, None], self._rival_quotes()], 1)
        self.logp = torch.zeros(self.games)
        off = torch.stack([self._decide(q.ask_off), self._decide(q.bid_off)], 1)

        hedged = self._decide(q.hedge, self.inv[:, 0] != 0).to(self.inv.dtype)
        change = -torch.sign(self.inv[:, 0]) * hedged
        rivals = self.inv[:, 1:]
        cut = (self.rand(DEALERS - 1) < 0.25) & (rivals.abs() >= CAP - 1)
        rivals = rivals - torch.sign(rivals) * cut
        inv = torch.cat([(self.inv[:, 0] + change)[:, None], rivals], 1)
        self.cash = self.cash - change * self.mid - HEDGE_COST * hedged

        flip = self.rand() > self.persist
        fresh = torch.where(self.rand() < 0.5, 1.0, -1.0)
        self.informed = torch.where(flip, fresh, self.informed)

        # who can trade: present, below the inventory cap, and switched on
        can = torch.stack([inv > -CAP, inv < CAP], 2) & self.present[..., None]
        can = torch.cat([(can[:, 0] & ~off)[:, None], can[:, 1:]], 1)
        weight = torch.exp(-self.picky[:, None, None] * quotes) * can
        come = (
            self.arrive[:, None]
            / 2
            * (1 + torch.stack([self.one_sided, -self.one_sided], 1) * self.informed[:, None])
        )
        p = come[:, None] * weight / (self.leave[:, None] + weight.sum(1))[:, None]  # [game, dealer, side]

        mine, y, drift = p[:, 0], inv[:, 0], self.drift * self.informed
        total = p.sum(1)
        reward = (
            (mine * (ours - self.impact[:, None])).sum(1)
            + self.impact * y * (total[:, 0] - total[:, 1])
            + drift * (y - mine[:, 0] + mine[:, 1])
            - self.charge * y**2
            - HEDGE_COST * hedged
        )
        self.charges = self.charges + self.charge * y**2
        # what each rival expects to make, without the inventory charge
        theirs, held = p[:, 1:], inv[:, 1:]
        self.rival_reward = (
            (theirs * (quotes[:, 1:] - self.impact[:, None, None])).sum(2)
            + (self.impact * (total[:, 0] - total[:, 1]))[:, None] * held
            + drift[:, None] * (held - theirs[..., 0] + theirs[..., 1])
            - HEDGE_COST * cut
        ) * self.present[:, 1:]

        flat = p.transpose(1, 2).reshape(self.games, 2 * DEALERS)  # all asks, then all bids
        pick = (self.rand(1) >= flat.cumsum(1)).sum(1)
        chances = torch.cat([flat, 1 - flat.sum(1, keepdim=True)], 1)
        self.logp = self.logp + chances.gather(1, pick[:, None])[:, 0].clamp(min=1e-6).log()
        hit = one_hot(pick, 2 * DEALERS + 1)[:, :-1].to(inv.dtype).view(self.games, 2, DEALERS)
        sold, bought = hit.unbind(1)
        inv = inv - sold + bought
        trade = (sold - bought).sum(1)
        own = sold[:, 0] - bought[:, 0]
        self.cash = self.cash + own * self.mid + sold[:, 0] * ours[:, 0] + bought[:, 0] * ours[:, 1]
        noise = self.noise * self._repeat(torch.randn(self.games // self.copies, generator=self.gen))
        before_jump = self.impact * trade + drift + noise
        self.mid = self.mid + before_jump

        # Jumps happen whatever we quote. We are picked off when the opposite price lands past a live
        # quote; the mid is then `push` further still. Both sizes below are smooth in our quote.
        depth = torch.maximum(ours, self.jump_start[:, None])
        room = torch.stack([inv[:, 0] > -CAP, inv[:, 0] < CAP], 1) & ~off
        reach = torch.exp(-(depth - self.jump_start[:, None]) / self.jump_size[:, None]) * room
        lost = depth + (self.jump_size + self.push)[:, None] - ours
        reward = reward - self.jump_chance * (reach * lost).sum(1)
        v = self.rand()
        up, down = v < self.jump_chance, (v >= self.jump_chance) & (v < 2 * self.jump_chance)
        side = torch.where(up, 0, 1)[:, None]
        r, d = reach.gather(1, side)[:, 0], depth.gather(1, side)[:, 0]
        hit_us, u = self.rand() < r, self.rand()
        beyond = d - self.jump_size * torch.log1p(-u)
        short = self.jump_start - self.jump_size * torch.log1p(-u * (1 - r))
        size = torch.where(hit_us, beyond, short) + self.push
        chance = torch.where(hit_us, r, 1 - r).clamp(min=1e-6).log()
        self.logp = self.logp + torch.where(up | down, chance, 0.0)
        picked_up, picked_down = up & hit_us, down & hit_us
        self.picked = picked_up.to(inv.dtype) - picked_down.to(inv.dtype)
        self.cash = self.cash + self.picked * self.mid + picked_up * ours[:, 0] + picked_down * ours[:, 1]
        jump = size * (up.to(inv.dtype) - down.to(inv.dtype))
        self.mid = self.mid + jump
        self.inv = torch.cat([(inv[:, 0] - self.picked)[:, None], inv[:, 1:]], 1)

        self._remember(quotes, off, sold - bought, trade, before_jump + jump, jump)
        profit = ((sold * quotes[..., 0] + bought * quotes[..., 1]) - 0.15 * (sold + bought))[:, 1:]
        after = self.view(slice(1, None))
        for _, rival in self.rivals:
            rival.learn(after, profit)
        return reward

    def _remember(self, quotes, off, won, trade, move, jump) -> None:
        hidden = ~self.present[..., None] | torch.cat(
            [off[:, None], torch.zeros_like(off)[:, None].expand(-1, DEALERS - 1, -1)], 1
        )
        shown = torch.where(hidden, 50.0, quotes)
        two = shown.topk(2, dim=1, largest=False).values
        best = torch.where(shown == two[:, :1], two[:, 1:], two[:, :1]).clamp(max=WIDE)
        self.mine = torch.where(hidden, 4.0, quotes)
        self.best = best
        self.best_fast, self.best_slow = _keep(self.best_fast, best, 0.3), _keep(self.best_slow, best, 0.04)
        self.mine_slow = _keep(self.mine_slow, self.mine.clamp(max=2), 0.04)
        self.won = torch.cat([(won[:, 0] + self.picked)[:, None], won[:, 1:]], 1)
        traded = trade.abs()
        self.share = self.share + 0.05 * traded[:, None] * (won.abs() - self.share)
        self.last_trade, self.last_move, self.last_jump = trade, move, jump
        small = move.clamp(-15, 15)
        self.flow_fast, self.flow_slow = _keep(self.flow_fast, trade, 0.2), _keep(self.flow_slow, trade, 0.05)
        self.ret_fast, self.ret_slow = _keep(self.ret_fast, small, 0.2), _keep(self.ret_slow, small, 0.05)
        self.impact_seen = self.impact_seen + 0.02 * traded * (trade * move - self.impact_seen)
        self.move_seen = _keep(self.move_seen, move.abs(), 0.03)
        self.jump_seen = _keep(self.jump_seen, jump.abs(), 0.03)

    def realised(self) -> Tensor:
        """Real cash plus inventory at the current price, minus the same inventory charges."""
        return self.cash + self.inv[:, 0] * self.mid - self.charges

    def detach(self) -> None:
        """Cut gradients here, for training on long games in pieces."""
        if hasattr(self.guest, "detach"):
            self.guest.detach()
        for thing in (self, *(rival for _, rival in self.rivals)):
            for name, value in vars(thing).items():
                if isinstance(value, Tensor) and value.requires_grad:
                    setattr(thing, name, value.detach())


@torch.no_grad()
def play(
    maker: Callable[[View], Quote], games: int, rivals: Sequence[str], seed: int, steps: int = 300, **kw
) -> Tensor:
    """Total expected reward of each game."""
    market, total = Market(games, rivals, seed, **kw), torch.zeros(games)
    for _ in range(steps):
        total = total + market.step(maker(market.view()))
    return total
