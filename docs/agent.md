# The learning agent and its three locked exams

A small network with memory quotes both sides, sizes nothing, and may switch a side off. It is trained
in the [simulated market](simulator.md) and tested on rival types and coins kept out of its training.
Scores are points per 300-step game. They are not a profit forecast.

## Result: the final agent, third exam

The final agent quotes in this simulator and on [real order books](real-markets.md). It sat its own exam
on 31 December 2026, against 8 new hidden rival types, with the same seven pass marks. It met all of them.

| Pass mark | Needed | Third exam |
|---|---|---|
| Lead over the best tuned rule | 10% | **14.1%** |
| Lead without the agent's best rival type | 10% | **13.4%** |
| 95% interval of the lead, across training seeds | above 0 | **13.1% to 15.1%** |
| Hidden rival types beaten | 6 of 8 | **7** |
| Training seeds ahead of the rule | 5 of 5 | **5** |
| Worst score an attacker could force | 0 or more | **+1.81** |
| Normal score lost to attack training | 5% at most | **0.4%** |

It scored 24.6 against 21.6 for the best rule, 16.0 for GLFT (54% more) and 14.5 for Avellaneda-Stoikov
(69% more). It was ahead on 32 of 34 coins, and behind one rival type, `gridbot` (21.3 against 22.2).
Attackers pushed the best rule to -4.7. SOL still loses money: -1.2.

**Scores from different exams cannot be compared**, because the rivals differ. Checked afterwards, the
second exam's agent leads by 13.0% on these rivals. So the final agent, which also handles real markets,
is about as good here as the one trained for the simulator alone.

The rest of this page is about the earlier agent and its two exams, unless it says otherwise.

## The first two exams

Pass marks, code, rivals and agents were hashed and pushed before each exam. Each was opened once.

| Pass mark | Needed | First exam | Second exam |
|---|---|---|---|
| Lead over the best tuned rule | 10% | 11.4% | **16.7%** |
| Lead without the agent's best rival type | 10% | **7.3%, missed** | **16.8%** |
| 95% interval of the lead, across training seeds | above 0 | 10.6% to 12.3% | **16.3% to 17.2%** |
| Hidden rival types beaten | 6 of 8 | 8 | **8** |
| Training seeds ahead of the rule | 5 of 5 | 5 | **5** |
| Worst score an attacker could force | 0 or more | +1.38 | **+0.38** |
| Normal score lost to attack training | 5% at most | 2.1% | **3.0%** |

**The first exam was not passed. The second was.** Between them the agent was changed once, as the plan
allowed, and 8 new hidden rival types were written.

**How much of that is a better agent?** Part of it. On the second exam's rivals and coins, the first
exam's agents lead by 12.4% and the new ones by 16.7%. The first agents would also have met every main
pass mark there (11.6% without their best type). So the new agent is better, but the second set of
rivals was also kinder on the mark that was missed. This comparison was made after the exam.

## Against each formula, second exam

| Formula, best of all its tuned versions on the exam | Score | Agent's lead |
|---|---|---|
| Fixed distance | 3.5 | 447% |
| Avellaneda-Stoikov | 9.5 | 100% |
| GLFT | 10.4 | 82% |
| Tuned rule | 15.2 | 25% |
| **Tuned rule that also backs off from danger** | **16.3** | **16.7%** |
| The same, after its own attack training | 16.0 | 18.6% |
| **Agent, average of 5 seeds** | **19.0** | |

The opponent is whichever of 26 tuned rule versions did best on the exam itself, which favours the rule.
AS and GLFT may hedge and stop quoting here, so they are stronger than as published.

By rival type the agent's lead runs from 1.6 to 3.7 points. It is ahead on 31 of 34 coins and behind on
APE (-2.2), GRIFFAIN (-0.5) and POL (-0.1). SOL loses money for both: -4.4 for the agent, -5.6 for the
rule. Not quoting would score 0.

## How it earns more

One seed against the rule on 16,000 games. Real cash after inventory charges was 18.1 a game, against a
score of 18.0.

| Per game | Agent | Rule |
|---|---|---|
| Units traded | 54 | 39 |
| Average inventory, of 6 | 1.4 | 1.1 |
| Side switched off | 22% | 24% |
| Games that lose money | 17% | 20% |

It trades more and carries a little more inventory. It almost never pays to hedge.

## Attacks

After training, attackers are searched afresh against each finished agent: settings of the tuned rule,
networks that ignore their own losses, networks that must break even, and one that gives trades away.

| Worst score forced, second exam | |
|---|---|
| Agent, three seeds | +1.93, +1.01, +0.38 |
| Agent, attackers that must break even | +2.40 |
| Best tuned rule | -4.73 |
| Tuned rule after its own attack training | -0.62 |

The attackers that hurt the agent most lose over 110 points a game themselves. Rivals may not quote more
than 0.3 beyond the mid. With a lower limit an earlier agent fell to about 0, not below. Attacks by
several dealers at once were not tested.

## What each part added

Lead on 14 development rival types, average of 3 seeds. Each block compares against the best rule at
that time, so compare within a block.

| Change | Lead | Kept |
|---|---|---|
| Full first version | 28.3% | |
| without randomly generated rivals | 29.2% | yes |
| without rivals that learn | 26.2% | no |
| without memory | 26.1% | no |
| without hidden layers | 9.4% | no |
| Exact gradients replaced by random quote changes (2 seeds) | -2.8%, 21.0% | no |

Then the rule was made stronger (below) and the agent's lead fell to about 15%.

| Change after the first exam | Effect | Kept |
|---|---|---|
| Harder markets in a quarter of training games | SOL -8.2 to -3.2, lead 20.8% to 21.5% | yes |
| 8 network attackers in attack training | worst forced score -0.05 to +0.83 | yes |

## What went wrong on the way

- **The first rule was too weak.** A review found it could not back off when jumps were common or a rival
  was far cheaper. Fixing that cut the agent's lead from about 28% to 15%.
- **Longer training opened a hole.** It scored better in normal play, but a profitable attacker pushed
  the agent to -3.0. It was dropped for the first exam and came back once the agent also trained against
  such attackers.
- **The first exam was missed**, because one rival type gave too much of the lead.

## Read this with care

- It is a simulator. How much customers care about price, how often they arrive and how often pick-offs
  hit us are assumptions.
- The 34 test coins are held out of training, but not untouched. Earlier prototypes used them, all three
  exams share them, and the harder training markets were added after seeing the agent do badly on SOL, a test
  coin. Without SOL the second lead is 16.4%.
- Hidden rivals were written by a separate AI coding agent told not to look at this agent, and stayed
  unread until each exam. It was not fully blind: a short project summary was visible to it, by the third
  exam with earlier headline results, though nothing on how the agent works. No outside person wrote any.
- Formulas were tuned with six searches each for each exam. A reviewer's version of the rule with 12 more
  terms cut the first agent's development lead by a further 1.6 points. It was not in the exams.
- Seven design experiments were run, all on development rivals.

## Reproduce

The exams are at git tags `sim-exam-1` to `sim-exam-3`. The files of the first two are in `exams/first`
and `exams/second`.

```
python -m skew.train recipe SEED FOLDER   # one agent, about 70 minutes with five at once
python -m skew.exam rehearse              # the same steps on development rivals
```
