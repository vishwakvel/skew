# Prior work

The three closest papers, read in full (text and tables, not the figures).

| | [Spooner & Savani 2020](https://arxiv.org/abs/2003.01820) | [Wang, Ventre & Polukarov: To Quote or not To Quote](https://arxiv.org/abs/2508.16588) | [Wang, Ventre & Polukarov 2025: Competition without Collusion](https://arxiv.org/abs/2510.25929) |
|---|---|---|---|
| Market | One synthetic asset, Avellaneda-Stoikov style (§2) | Same model (§3) | One synthetic asset, random-walk price, shared fills (§3.1) |
| Learning method | Actor-critic, NAC-S(λ) (§4.1) | SAC and DQN (§4) | PPO (§3.4) |
| Adversary | Controls drift, arrival rate and fill decay (§4) | Same, trained first and then frozen (§4.1) | Controls order flow and volatility; a separate rival maker is paid to hurt the agent (§3.3) |
| Baselines | Makers trained without the strategic adversary (§5.2) | Always-quoting maker (§5.2) | Makers in a fixed market (§5.1) |
| Baseline tuning | Not stated | Not stated | Not stated |
| Unseen opponents | No; checks that a retrained adversary does not deviate (§5.2) | None described | **Yes:** agents meet a rival or adversary absent from their training (§5.1, §5.5) |
| Unseen assets | No | No | No |
| Real market data | No | No | No |
| Can stop quoting | No | **Yes**, per side; rarely used (§4.2, §5) | No |

## What this project may and may not claim

| Part | Already done? |
|---|---|
| Training a market maker against an adversary | Yes, 2020 |
| Choosing not to quote | Yes |
| Testing against an opponent not seen in training | Yes, on a small scale |
| Several unseen rival *types*, with pass marks fixed beforehand | Not in these three |
| Attackers searched afresh after training, aimed at the finished agent | Partly: the 2020 equilibrium check is close |
| Unseen assets | Not in these three |
| Recorded and live markets, beside real makers' results | Not in these three |

**Fair wording:** "combines adversarial training with tests on unseen rival types, unseen coins and real markets."
**Not fair:** "first" anything. Three papers are not a full literature review.
