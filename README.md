# Skew

A reinforcement learning market maker, trained against adversarial dealers and tested on real markets.

**The question:** can an RL market maker stay good when its rivals, coins and days are all new, and how close does it get to real market makers?

## Approach

- **Simulated dealer market:** the agent quotes against rivals it has never met, including rivals trained to exploit it.
- **Real markets:** the same agent is tested on recorded and live Hyperliquid data, with strict fills, fees and delays charged.
- **Baselines:** Avellaneda-Stoikov, GLFT and a heavily tuned rule, all given the same information and costs.
- **Locked exams:** pass marks are written before each final test, and each test is opened once.

## Results so far (simulator only)

In a [locked exam](docs/agent.md) against 8 hidden rival types on 34 coins kept out of training, five agents:

- beat the best heavily tuned rule by **16.7%**, GLFT by 82% and Avellaneda-Stoikov by 100%
- beat it against all 8 rival types, with every training seed
- stayed above zero under every attack searched for, where the best rule fell to -4.7

This was the second exam. The first missed one of its seven pass marks, and
[the write-up](docs/agent.md) covers both. None of this is evidence of profit in a real market.

## Status

- Live recorder: running.
- [Simulated market](docs/simulator.md) and [learning agent](docs/agent.md): done.
- Next: the same agent on recorded, then live, real markets.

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
