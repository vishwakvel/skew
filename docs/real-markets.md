# One agent on real markets

The [simulator agent](agent.md) was retrained to quote in two places: the simulated dealer market and
recorded Hyperliquid order books. It was then tested on two days recorded after everything was fixed.

## Result

**On real data the agent ties the best tuned formula. It does not beat it, and the pass mark was missed.**

29 and 30 December 2026, 30 coins, 10,170 windows of 400 seconds. The rules, code, formulas and agents
were hashed and pushed before either day was opened. It was scored once.

| Against | Agent's cost per fill | 95% range, by coin |
|---|---|---|
| **Rule, tuned apart for each spread range (the best formula)** | **2.1% higher** | **4.5% higher to 0.6% lower** |
| Price prediction plus a formula, no learning by trial | 2.6% lower | 2.7% higher to 9.3% lower |
| Avellaneda-Stoikov | 6.7% lower | 1.6% to 13.3% lower |
| GLFT | 9.0% lower | 3.8% to 14.8% lower |
| Fixed distance | 13.4% lower | 6.9% to 20.9% lower |

- **Pass mark:** all 5 training seeds cheaper than the best formula at each volume, and the range above
  zero. Leads by seed: 0.0%, -2.6%, -1.5%, -3.3%, -3.0%. **Missed.**
- Only the comparison with the best formula was judged. The others were worked out afterwards.
- Everything loses money: 1.63 basis points a fill for the agent, 1.60 for the rule, before the 1.5
  point maker fee. Nothing here is evidence of profit.
- By day: -2.2% and -2.0%. The agent scores higher than the rule on 10 of 30 coins, and higher than AS
  and GLFT on 23.

Cost per fill in basis points, strict fills, usual delay:

| Fills a window | 28 | 40 | 52 |
|---|---|---|---|
| Rule | 1.51 | 1.61 | 1.69 |
| **Agent, average of 5 seeds** | **1.55** | **1.64** | **1.72** |
| Prediction + formula | 1.63 | 1.68 | 1.73 |
| Avellaneda-Stoikov | 1.68 | 1.75 | 1.86 |
| GLFT | 1.68 | 1.80 | 1.91 |
| Fixed distance | 1.75 | 1.90 | 2.02 |

### Why it is not ahead

The agent ends a window holding more than the rule. Closing that at the market is charged. Without the
charge the agent would lead by 4.3% (1.1% to 8.6%). The charge was added to the main score before the
test, though it was known to hurt the agent, because leftover inventory is not free. Neither side was
tuned or trained with it.

## Does it depend on the assumptions?

Lead over the best formula at each setting. Formulas were retuned for every delay.

| | Lead |
|---|---|
| Usual delay (about 550 ms), strict fills | -2.1% |
| Also filled once the queue ahead of us has traded | -2.3% |
| Also filled by any trade at our price (first in line) | -4.6% |
| No delay | +3.6% |
| 100 ms | 0.0% |
| 500 ms | -1.2% |
| 1,000 ms | +0.1% |

No setting changes the conclusion.

## Against real market makers

Average result 60 seconds after a fill, in basis points, on the same coins and windows.

| | |
|---|---|
| Average real maker, weighted to our coins | **-0.87** |
| Agent, no delay and first in line | -1.23 |
| Agent, no delay | -1.40 |
| Agent, first in line | -1.46 |
| **Agent** | **-1.67** |
| Median wallet with 200 fills or more (641 wallets) | -2.74 |

The average real fill does better than ours. Speed and place in line explain about half of the gap. The
agent beats 59% of wallets, but on 28 December, a day used for development, it beat 38%, so that share
moves a lot from day to day.

## How it was tested

- **Referee:** an event-by-event replay of quotes and trades. Orders take 200 ms to arrive, and news
  arrives as late as it did when recorded. The agent learns of its own fills late too. Orders that would
  cross are rejected. Under strict fills, trading at our price is not enough: the market must go past it.
- **Charges:** price moves, hedges at the taker fee, funding, requests beyond the free allowance, and
  closing what is left. The maker fee is the same for everyone and is shown apart.
- **Fast replay for training:** matched the referee to 0.01% on 350 real windows with luck removed.
- **Equal volume:** quoting less always costs less, so makers are compared at the same number of fills,
  averaged over 28 to 52 a window, each against the cheapest formula at that volume.
- **Same tools for all:** formulas may skew, hedge and stop quoting, and see the same measurements. Each
  is tuned for 6 spread ranges at 6 trading levels. The agent is one network for everything.

## What each part added

26 to 28 December, 3 seeds, points a window against the full agent, 95% range over coins, hours and seeds.

| Removed | Change on real data | Decision |
|---|---|---|
| Hidden layers | -6.75 (-11.7 to -2.6) | keep |
| Memory | +0.35 (-2.3 to +2.5) | keep: worse without it in the simulator, 3 of 3 seeds |
| Order book signal | -0.03 (-1.3 to +1.2) | removed |
| Bitcoin's price | +0.29 (-1.0 to +1.7) | removed |

The order book had looked useful on days the agent trained on. That did not carry over to new days.

**One agent for both places works.** On 26 to 28 December it scored the same as agents trained only on real
data (49.3 each, before the second attack round below). On development rivals it is within about 2% of the
simulator specialists.

**Attack training** took two rounds. After the first, one of 15 searches pushed one seed to -1.02. The
attackers found were added to training. After the second, 25 fresh searches failed to push any seed below
+1.85, at a cost of 0.6% of its normal score. This agent later passed its own
locked simulator exam, 14.1% ahead of the best rule: see [the simulator write-up](agent.md).

## What went wrong on the way

- **An early lead of 20 to 24% was false.** Each formula had one setting for all coins, measured in
  spreads, while the agent could see how wide each coin's spread was. An independent review caught it.
  Tuned apart for six spread ranges, the best formula erased the lead. The simulator exam was checked for
  the same flaw: picking the best saved formula for each coin in hindsight still leaves 14%.
- **More data was tried as a way out.** Agents trained on the test period itself led by 21 to 23% there,
  but agents trained on its first two days lost by 4 to 5% on the third. That is memorising. The rule set
  beforehand for reading this check said to go on improving the agent. It was not followed, because it
  could not tell skill from memory. Those agents were thrown away.
- **An earlier prototype knew its fills at once.** Real fills are learned about late. Fixed.
- **The downloaded history has three unmarked holes** of 90 to 154 seconds. Windows touching them are left
  out.

## Read this with care

- Two holiday days cannot measure day-to-day luck. The ranges cover luck across coins and hours.
- The agent and the formulas trained on these 30 coins, on other days. Held-out coins are still shut.
- A replay cannot show how others would react to our quotes, or our true place in the queue.
- The agent never trained with an order delay under 200 ms. Formulas for the other delays had a smaller
  tuning budget than those for the usual one.

## Reproduce

Needs the recorded days, which are not in the repository. Results are in `exams/real_rehearsal*.json`.

```
python -m skew.windows funding DAY...    # funding rates
python -m skew.rehearsal play DAY...     # every maker through the referee, 26 minutes for two days
python -m skew.rehearsal judge DAY...
```

## Live paper trading

On 1 January 2027 the agent, the rule and GLFT quoted live prices with pretend money. Replaying the day for
the 30 training coins gave 2,089,335 decisions, 99.9993% of them identical, with the same profit.

A 14-day test on 18 held-out coins (`exams/final.json`) was locked, then stopped on its first day to finish
the project. It was never opened, so it has no result. A review then fixed eight problems in the code, none of which
changed a result above, so running that test later needs a fresh lock.
