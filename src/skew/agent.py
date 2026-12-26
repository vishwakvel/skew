"""The learning market maker: a small network with memory.

Memory reads the market only. The network then answers for every inventory level at once and the
current one is looked up, so recorded markets can later be scored at all levels in one pass.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn

from skew.views import CAP, Quote, View

LEVELS = 2 * CAP + 1
ACTIONS = 5  # ask, bid, hedge, ask off, bid off


def market_inputs(v: View) -> Tensor:
    """What the memory reads, scaled to roughly -1..1. Nothing about our own position."""
    one = [
        *(v.last_trade, 2 * v.flow_fast, 4 * v.flow_slow),
        *(v.last_move / 2, v.ret_fast, 2 * v.ret_slow),
        *(v.move - 1.5, 2 * v.impact, 2 * v.jump_size - 0.3, v.last_jump / 2),
    ]
    two = [2 * (x - 0.7) for x in (v.best, v.best_fast, v.best_slow)]
    return torch.cat([torch.stack(one, -1), *two], -1).clamp(-5, 5)


INPUTS = 16
REAL_INPUTS = INPUTS + 15  # what only real markets have, the bonus, and which arena this is
GROUPS = {"book": [16], "bitcoin": [19, 20, 21, 22]}  # inputs that can be blanked, to see if they matter


class Agent(nn.Module):
    def __init__(
        self,
        seed: int = 0,
        memory: bool = True,
        hidden: bool = True,
        size: int = 80,
        real: bool = False,
        blind: Sequence[str] = (),
    ):
        super().__init__()
        self.config = {"memory": memory, "hidden": hidden, "size": size, "real": real, "blind": list(blind)}
        self.inputs = REAL_INPUTS if real else INPUTS
        self.blank = [i for group in blind for i in GROUPS[group]]
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            if hidden:
                self.read = nn.Linear(self.inputs, size)
                self.memory = nn.GRUCell(size, size) if memory else None
                self.mix = nn.Linear(2 * size if memory else size, size)
            self.out = nn.Linear(size if hidden else self.inputs, LEVELS * ACTIONS)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
            self.out.bias.zero_()
        q = torch.arange(-CAP, CAP + 1.0)
        off = torch.full_like(q, -2.5)
        start = [0.7 - 0.08 * q, 0.7 + 0.08 * q, 2 * (q.abs() - CAP - 0.5), off, off]
        self.register_buffer("start", torch.stack(start, 1), persistent=False)
        self.register_buffer("scale", torch.tensor([0.5, 0.5, 2.0, 2.0, 2.0]), persistent=False)

    def forward(self, x: Tensor, state: Tensor | None) -> tuple[Tensor, Tensor | None, Tensor]:
        """Answers for every inventory level [game, level, action], the new memory, and the features.
        The simulator gives only the first inputs, and the rest are then blank."""
        if x.shape[1] < self.inputs:
            x = nn.functional.pad(x, (0, self.inputs - x.shape[1]))
        if self.blank:
            x = x.index_fill(1, torch.tensor(self.blank), 0.0)
        y = x
        if self.config["hidden"]:
            y = torch.tanh(self.read(x))
            if self.memory is not None:
                state = self.memory(y, state)
                y = torch.cat([y, state], 1)
            y = torch.relu(self.mix(y))
        table = self.start + self.scale * self.out(y).view(len(x), LEVELS, ACTIONS)
        return table, state, y

    def maker(self) -> "Player":
        """A fresh player with empty memory."""
        return Player(self)


class Player:
    def __init__(self, agent: Agent):
        self.agent, self.state = agent, None

    def __call__(self, v: View) -> Quote:
        table, self.state, _ = self.agent(market_inputs(v), self.state)
        return at_inventory(table, v.inv)

    def detach(self) -> None:
        if self.state is not None:
            self.state = self.state.detach()


def at_inventory(table: Tensor, inv: Tensor) -> Quote:
    row = (inv.detach().round().long() + CAP)[:, None, None].expand(-1, 1, ACTIONS)
    return Quote(*table.gather(1, row)[:, 0].unbind(1))


def save(agent: Agent, path: Path) -> None:
    torch.save({"config": agent.config, "weights": agent.state_dict()}, path)


def load(path: Path) -> Agent:
    saved = torch.load(path, weights_only=True)
    agent = Agent(**saved["config"])
    agent.load_state_dict(saved["weights"])
    return agent.eval()
