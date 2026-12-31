# Skew

A reinforcement learning market maker, trained against adversarial dealers and tested on real markets.

**The question:** can an RL market maker stay good when its rivals, coins and days are all new, and how close does it get to real market makers?

## Approach

- **Simulated dealer market:** the agent quotes against rivals it has never met, including rivals trained to exploit it.
- **Real markets:** the same agent is tested on recorded and live Hyperliquid data, with strict fills, fees and delays charged.
- **Baselines:** Avellaneda-Stoikov, GLFT and a heavily tuned rule, all given the same information and costs.
- **Locked exams:** pass marks are written before each final test, and each test is opened once.

## Results so far

**In the simulator it wins. On real data it ties.**

### Simulator

In a [locked exam](docs/agent.md) against 8 hidden rival types on 34 coins kept out of training, five agents:

- beat the best heavily tuned rule by **14.1%**, GLFT by 54% and Avellaneda-Stoikov by 69%
- beat it against 7 of the 8 rival types, with every training seed
- stayed above zero under every attack searched for, where the best rule fell to -4.7

This was the final agent's own exam, the project's third. An earlier agent missed one of seven pass marks
in the first and won the second by 16.7%, and [the write-up](docs/agent.md) covers all three.

### Recorded real markets

The same agent, in a
[locked test](docs/real-markets.md) on two new days and 30 coins, at equal trading volume:

- **tied the best formula**: its cost per fill was 2.1% higher (95% range: 4.5% higher to 0.6% lower), so
  it **missed its pass mark**. That formula was tuned apart for each of six spread ranges
- cost 9% less per fill than GLFT and 7% less than Avellaneda-Stoikov
- did worse than the average real market maker, with about half of that gap from speed and place in line

An early 20% lead on real data turned out to be an unfair comparison, and
[the write-up](docs/real-markets.md) says how. Every maker here loses money before any rebates, so none
of this is evidence of profit.

## Status

- Live recorder: running.
- [Simulated market](docs/simulator.md) and [learning agent](docs/agent.md): done.
- [Recorded real markets](docs/real-markets.md): done.
- Live paper trading: running. On its first 30 live windows, all 12,000 decisions matched the replay.
- Running: a [locked test](exams/final.json) on 14 new days, from 1 January 2027, and 18 coins kept out of
  training.

Paper trading only: no wallets, keys or orders.

## Run the tests

```
uv run pytest
```

## Paper trade live

```
python -m skew.paper run               # quote on live prices with pretend money, until stopped
python -m skew.page                    # keep data/paper/live.html up to date
python -m skew.paper match 2027-01-01  # replay a finished day and compare every decision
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
