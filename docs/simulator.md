# The simulated market

Up to four dealers quote one coin: ours and one to three rivals. Each game lasts 300 steps, and
thousands of games run side by side. Prices are in units of the coin's typical spread, so the usual
best quote sits 0.5 from the mid.

## One step

1. Every dealer quotes at once, seeing only the past.
2. Our maker may switch a side off, or pay 0.7 to cut its inventory by one unit.
3. A customer may arrive. Buyers and sellers come in waves. The customer picks a dealer, with better prices more likely to win, or walks away.
4. The trade pushes the price, waves of one-sided trading drift it, and noise moves it.
5. Sometimes the price jumps before we can move our quote. If the best opposite price passes our quote,
   we are picked off.
6. Holding inventory costs a small charge that grows with its square. No dealer may hold more than 6.

`Market.step` returns the expected reward given the quotes. Separate books track real cash. The two
must agree on average, and a test checks it.

## Measured or assumed

| Setting, per step | Source | Middle value (5% to 95% of coins) |
|---|---|---|
| Lasting price push per trade | measured | 0.296 (0.041 to 0.541) |
| How one-sided waves of trading are | measured | 0.364 (0.213 to 0.474) |
| Chance a wave survives a step | measured | 0.976 (0.912 to 0.991) |
| Price drift during a wave | measured | -0.029 (-0.105 to 0.016) |
| Price noise, jumps included | measured | 1.344 (0.821 to 2.089) |
| Extra cost of a pick-off, beyond how far the best price passed our quote | measured | 0.661 (0.302 to 0.877) |
| Pick-off chance and size | measured, 7,866 stretches of trading | 0.185 and 0.474 |
| Share of pick-offs that hit us | **assumed**, random per game | |
| How often customers arrive | **assumed**, 0.5 to 0.9 a step | |
| How much customers care about price | **assumed**, 4 to 12 | |
| When customers walk away | **assumed** | |
| Cost of hedging and of inventory | **assumed** | |

- Real data counts trades, the simulator counts steps, and about 0.6 trades happen per step.
  Measurements are converted using that figure.
- Drift is usually slightly negative: trading that can be predicted moves the price less.
- A pick-off is costed at the mid one second after the market reaches our quote.
- The chance of a jump is limited to 0.45 a side. Where the data shows more, jumps start further out,
  which keeps the measured rate at half a spread.

Measured settings come from 66 of the 68 training coins, on days before July 2026. Two coins, 0G and
SKR, traded too little. The 34 held-out coins were measured later, only for the exams. Public trades cannot reveal the assumed settings,
so most are drawn from wide ranges and no maker is told them.

## Does learning find the right answer?

In a small two-dealer game the best strategy can be computed exactly. Five agents learned that game
from scratch by playing themselves for 12 minutes each. The score is how much a perfect opponent could
gain by exploiting the agent, as a share of the game's value at equilibrium. The limit, set beforehand,
was an average of 5%.

| Seed | 1 | 2 | 3 | 4 | 5 | Average |
|---|---|---|---|---|---|---|
| Perfect reply gains | 3.3% | 3.0% | 3.1% | 2.9% | 2.6% | **3.0%** |

**Passed.** When playing themselves the agents earn 1% to 3% more than at equilibrium.

Run one seed with `python -m skew.theory SEED MINUTES FOLDER`.

## The formulas to beat

These are the scores from when the simulator was finished. The rule was later made stronger and every
formula tuned again: see [the agent](agent.md).

Scores are average points per 300-step game, against the training rivals. Each formula was searched
from four random starts, then twice more from its best result. Each score uses 40,000 games that its
search never saw.

| Formula | Best score | All six searches |
|---|---|---|
| Fixed distance | 2.2 | 2.0 to 2.2 |
| Avellaneda-Stoikov | 9.4 | 8.9 to 9.4 |
| GLFT | 9.8 | 9.5 to 9.8 |
| **Tuned rule** | **14.1** | 13.8 to 14.1 |

The tuned rule follows the best rival, leans against inventory and with the flow, and widens in danger.
Every formula may hedge and may stop quoting a side past a tuned cutoff, because the learning agent can
do both. AS and GLFT are therefore stronger here than as published.

## When pick-offs get worse

The share of pick-offs that hit us is the assumption that matters most, so here it is at fixed values.
The first column is the normal game, where it varies. The last column has rivals no formula was tuned
on. Standard errors are 0.4 or less. Settings are not retuned for each column.

| Formula | Normal | None hit | A quarter | All hit | New rivals |
|---|---|---|---|---|---|
| Fixed distance | 1.9 | 6.8 | 2.0 | -12.5 | 3.1 |
| Avellaneda-Stoikov | 9.1 | 14.2 | 9.2 | -5.7 | 10.3 |
| GLFT | 9.5 | 15.3 | 9.6 | -7.9 | 10.8 |
| **Tuned rule** | **13.9** | **18.5** | **12.8** | **5.1** | **14.7** |
| Quote nothing | 0 | 0 | 0 | 0 | 0 |

If every pick-off hits, AS and GLFT with these settings lose money and quoting nothing beats them. Any
headline result should be read next to this table.

Reproduce with `python -m skew.baselines tune` and `python -m skew.baselines stress`.

## What an independent review changed

A review of the first version found that pick-offs cost about half of what the data shows, that the most
dangerous markets were softened, that per-trade numbers were used per step, that the simpler formulas
could not stop quoting, and that gradients ignored the size of jumps. All were fixed and every formula
was retuned. `tests/test_review_fixes.py` holds a test for each.

## Known limits

- Waves of one-sided trading come out weaker than in real data once dealers manage inventory: trades 5
  apart agree 0.065 of the time beyond chance, against 0.11 in the data used for that check. Flow
  signals are worth less here than they may be in reality.
- Scores depend on how coins are weighted. Every coin counts equally here, and busy coins get picked off
  more.
- Rivals react to quotes, but they are programs we wrote, not real firms.
- Some rivals react in sudden steps. Gradients taken through the simulator miss those.
- Trades are one unit each, and there is no queue: customers choose by price and chance.
- Rivals are not picked off by jumps. Only our maker is.
- A good score here is not a profit forecast.
