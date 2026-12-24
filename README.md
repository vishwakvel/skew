# Skew

A reinforcement learning market maker, trained against adversarial dealers and tested on real markets.

**The question:** can an RL market maker stay good when its rivals, coins and days are all new, and how close does it get to real market makers?

## Approach

- **Simulated dealer market:** the agent quotes against rivals it has never met, including rivals trained to exploit it.
- **Real markets:** the same agent is tested on recorded and live Hyperliquid data, with strict fills, fees and delays charged.
- **Baselines:** Avellaneda-Stoikov, GLFT and a heavily tuned rule, all given the same information and costs.
- **Locked exams:** pass marks are written before each final test, and each test is opened once.

## Status

Design finished, build starting. Results will be added as each exam is run.

Paper trading only: no wallets, keys or orders.

## Run the tests

```
uv run pytest
```
