# Skew

A reinforcement learning market maker, trained against adversarial dealers and tested on real markets.

**The question:** can an RL market maker stay good when its rivals, coins and days are all new, and how close does it get to real market makers?

## Approach

- **Simulated dealer market:** the agent quotes against rivals it has never met, including rivals trained to exploit it.
- **Real markets:** the same agent is tested on recorded and live Hyperliquid data, with strict fills, fees and delays charged.
- **Baselines:** Avellaneda-Stoikov, GLFT and a heavily tuned rule, all given the same information and costs.
- **Locked exams:** pass marks are written before each final test, and each test is opened once.

## Status

- Live recorder: running.
- [Simulated market](docs/simulator.md): built, with every formula tuned. Learning agents came within 3%
  of the exact solution in a small game.
- Next: the agent itself. Results will be added as each exam is run.

Paper trading only: no wallets, keys or orders.

## Run the tests

```
uv run pytest
```

## Record live data

Saves public prices, trades and funding for 65 coins, all day. Run from the project folder:

```
mkdir -p data/live
nohup caffeinate -is .venv/bin/python -m skew.record run >> data/live/recorder.log 2>&1 &   # start
tail data/live/recorder.log                                                                  # look
pkill -INT -f "skew.record run"                                                              # stop
```

It reconnects by itself and logs every gap in `data/live/gaps.jsonl`. It does not survive a
restart or a closed laptop lid, so start it again after either.

Check the last 24 hours with `uv run python -m skew.record check`.
