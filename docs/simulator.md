# The simulated market

Up to four dealers quote one coin: ours and one to three rivals. Each game lasts 300 steps, and
thousands of games run side by side. Prices are in units of the coin's typical spread, so the usual
best quote sits 0.5 from the mid.

## One step

1. Every dealer quotes at once, seeing only the past.
2. Our maker may switch a side off, or pay 0.7 to cut its inventory by one unit.
3. A customer may arrive. Some customers know where the price is heading, and that knowledge comes in
   waves. The customer picks a dealer, with better prices more likely to win, or walks away.
4. The trade pushes the price, informed waves pull it, and noise moves it.
5. Sometimes the price jumps before we can move our quote. If it jumps past the quote, we are picked off.
6. Holding inventory costs a small charge that grows with its square. No dealer may hold more than 6.

`Market.step` returns the expected reward given the quotes. Separate books track real cash. The two
must agree on average, and a test checks it.

## Measured or assumed

| Setting | Source | Middle value (5% to 95% of coins) |
|---|---|---|
| Price push per trade | measured | 0.255 (0.046 to 0.473) |
| How one-sided informed waves are | measured | 0.364 (0.213 to 0.474) |
| Chance a wave survives each trade | measured | 0.961 (0.858 to 0.985) |
| Price drift during a wave | measured | 0.000 (0.000 to 0.022) |
| Price move per trade | measured | 1.777 (1.062 to 2.723) |
| Pick-off chance and size | measured, 7,866 stretches of trading | 0.309 and 0.474 |
| Share of pick-offs that hit us | **assumed**, random per game | |
| How often customers arrive | **assumed**, 0.5 to 0.9 a step | |
| How much customers care about price | **assumed**, 4 to 12 | |
| When customers walk away | **assumed** | |
| Cost of hedging and of inventory | **assumed** | |

Measured settings come from 66 of the 68 training coins, on days before July 2026. Two coins, 0G and
SKR, traded too little. No held-out coin was read. Public trades cannot reveal the assumed settings,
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
