# Skew

A reinforcement learning market maker, trained against adversarial rivals and tested on real crypto order books.

![Scores in the locked simulator exam](docs/simulator-exam.svg)

## Results

**Simulator exam**, with code and pass marks locked beforehand, on 8 rival types and 34 coins kept out of training:

- Beat the best tuned rule by **14%**, GLFT by **54%** and Avellaneda-Stoikov by **69%**
- Ahead on 32 of 34 coins and against 7 of 8 rival types, with all 5 training seeds
- Kept a positive score under every attack found, while the best rule was pushed to -4.7

**Recorded Hyperliquid data**, two held-out days and 30 coins, at equal trading volume:

- **9%** lower cost per fill than GLFT and **7%** lower than Avellaneda-Stoikov

**Live paper trading**, 30 coins over about a day:

- **2.1 million** live decisions, 99.999% identical to an offline replay

## How it works

- **Agent:** a small recurrent network in PyTorch that sets both quotes each second, manages inventory and can pull a side.
- **Training:** gradients through a simulator measured from real trades, then practice against attackers that evolve to exploit it.
- **Replay:** event by event, charging for order delay, fees, hedging and leftover inventory.

More detail: [agent](docs/agent.md), [simulator](docs/simulator.md), [real markets](docs/real-markets.md).

## Run

```
uv run pytest               # tests
python -m skew.record run   # record live public data
python -m skew.paper run    # paper trade on live prices
```

Paper trading only: no wallets, keys or real orders.
