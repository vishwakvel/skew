"""What a dealer posts and what a dealer can see. Nothing hidden may be added to `View`."""

from dataclasses import dataclass

import torch
from torch import Tensor

ALWAYS, NEVER = 20.0, -20.0  # logits for "certainly" and "certainly not"
CAP = 6  # most units a dealer may hold
SIDE = torch.tensor([-1.0, 1.0])  # [ask, bid]: a long dealer moves the ask in and the bid out


@dataclass
class Quote:
    """Distances from the mid (half a typical spread is 0.5) and three yes/no logits."""

    ask: Tensor
    bid: Tensor
    hedge: Tensor  # pay to cut one unit of inventory
    ask_off: Tensor  # stop quoting this side
    bid_off: Tensor


@dataclass
class View:
    """One dealer's view, shape (games,), or all rivals' views at once, shape (games, slots).

    Fields marked [2] have a last axis of ask and bid.
    """

    inv: Tensor
    mine: Tensor  # own last quote [2]
    mine_slow: Tensor  # [2]
    best: Tensor  # best quote among the other dealers [2]
    best_fast: Tensor  # [2]
    best_slow: Tensor  # [2]
    won: Tensor  # own last trade: +1 sold, -1 bought
    share: Tensor  # share of recent trades won
    last_trade: Tensor  # last trade by anyone: +1 the customer bought
    flow_fast: Tensor
    flow_slow: Tensor
    ret_fast: Tensor
    ret_slow: Tensor
    last_move: Tensor
    move: Tensor  # typical size of a price move
    impact: Tensor  # how far trades have been pushing the price
    jump_size: Tensor  # recent jumps
    last_jump: Tensor
