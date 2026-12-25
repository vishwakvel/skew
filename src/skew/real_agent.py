"""The agent in recorded markets: what it reads there, and how it practises.

The first inputs mean the same as in the simulator. The rest are blank there.
"""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from skew.agent import Agent, market_inputs
from skew.real_rules import BONUSES, FIT, FIT_DELAYS, RISK
from skew.replay import Batch, fetch, join, objective, part, value
from skew.views import CAP
from skew.windows import NAMES, VIEW

SECONDS_A_STEP, WARM = 100, 40  # seconds scored in one training step, and memory warm-up before them
CHECK_WINDOWS = 1200
START = torch.softmax(-0.7 * torch.arange(-CAP, CAP + 1.0).abs(), 0)  # inventories to practise from


def real_inputs(b: Batch, bonus: Tensor) -> Tensor:
    """What the agent reads at each second: [window, second, REAL_INPUTS]."""
    seen = b.seen
    by_name = {n: seen[..., k] for k, n in enumerate(NAMES)}
    pairs = {n: seen[..., k : k + 2] for k, n in ((0, "best"), (2, "best_fast"), (4, "best_slow"))}
    shared = market_inputs(SimpleNamespace(**{n: by_name[n] for n in VIEW[6:]}, **pairs))
    squash = lambda x: x.sign() * x.abs().log1p() / 2
    extra = [
        by_name["imbalance"],
        *(squash(by_name[n]) for n in ("ret_30", "ret_300", "btc_1", "btc_5", "btc_30", "btc_300")),
        *(by_name["trades_5"] - 2, by_name["trades_60"] / 2 - 2),
        *(by_name["since_trade"], by_name["since_quote"], by_name["spread_bps"].log() - 1),
        2 * by_name["info_delay"] - 0.8,
        (bonus[:, None].to(seen.dtype) / 2 - 1).expand(seen.shape[:2]),
        torch.ones_like(seen[..., 0]),
    ]
    return torch.cat([shared, torch.stack(extra, -1)], -1).clamp(-5, 5)


def tables(agent: Agent, x: Tensor) -> Tensor:
    """The agent's answers for every second and inventory: [window, second, 13, 5]."""
    state, out = None, []
    for now in x.unbind(1):
        table, state, _ = agent(now, state)
        out.append(table)
    return torch.stack(out, 1)


def expected(agent: Agent, b: Batch, bonus: Tensor, warm: int) -> Tensor:
    """Exact expected score of the seconds after `warm`, averaged over windows."""
    table = tables(agent, real_inputs(b, bonus))[:, warm:]
    return objective(table, part(b, slice(None), slice(warm, None)), bonus, RISK, START)


class Practice:
    """Recorded windows to practise on: at the delays that were recorded, and at random ones."""

    def __init__(self, train: Sequence[Batch], check: Sequence[Batch], gen: torch.Generator, windows: int):
        self.train, self.held, self.gen, self.windows = train, check, gen, windows

    @classmethod
    def from_disk(cls, gen: torch.Generator, plan) -> "Practice":
        """The fit days. The same few windows are kept out of practice in every run, for checks."""
        train, check = [], []
        for path in (FIT, FIT_DELAYS):
            data, _ = fetch(Path(path))
            order = torch.randperm(len(data.move), generator=torch.Generator().manual_seed(0))
            keep = CHECK_WINDOWS if path == FIT else 0
            train.append((data, order[keep:]))
            if keep:
                check.append(part(data, order[:keep].sort().values))
        return cls(train, check, gen, plan.windows)

    def _draw(self, source, n: int, seconds: slice) -> Batch:
        data, rows = source if isinstance(source, tuple) else (source, torch.arange(len(source.move)))
        pick = rows[torch.randint(len(rows), (n,), generator=self.gen)]
        return Batch(*(x[pick] if x.ndim == 1 else x[pick, seconds] for x in vars(data).values()))

    def step(self, agent: Agent, opt: torch.optim.Optimizer) -> float:
        seconds = self._first_second()
        each = self.windows // len(self.train)
        b = join([self._draw(s, each, seconds) for s in self.train])
        bonus = BONUSES[-1] * torch.rand(len(b.move), generator=self.gen)
        score = expected(agent, b, bonus, WARM)
        opt.zero_grad()
        (-score).backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        opt.step()
        return score.item()

    def _first_second(self) -> slice:
        total = self.train[0][0] if isinstance(self.train[0], tuple) else self.train[0]
        last = total.move.shape[1] - SECONDS_A_STEP - WARM
        a = int(torch.randint(last + 1, (1,), generator=self.gen))
        return slice(a, a + SECONDS_A_STEP + WARM)

    @torch.no_grad()
    def check(self, agent: Agent) -> float:
        """Average score a window, starting flat, over all six bonuses, on windows kept for this."""
        return sum(real_score(agent, b, bonus) for b in self.held for bonus in BONUSES) / (
            len(self.held) * len(BONUSES)
        )


@torch.no_grad()
def real_score(agent: Agent, b: Batch, bonus: float) -> float:
    total = 0.0
    for k in range(0, len(b.move), 512):
        some = part(b, slice(k, k + 512))
        paid = torch.full((len(some.move),), bonus)
        total += value(tables(agent, real_inputs(some, paid)), some, paid, RISK)[:, CAP].sum().item()
    return total / len(b.move)
