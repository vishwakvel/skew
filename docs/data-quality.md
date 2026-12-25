# Data quality

## Downloaded history

First day of each month, July 2025 to December 2026. Training coins and BTC only; held-out coins are not inspected.

| | Quotes | Trades |
|---|---|---|
| Rows kept | 54,182,780 | 17,522,952 |
| Empty or missing side | 0 | 0 |
| Crossed | 0 | n/a |
| Older than a row already seen | 16 | 0 |
| Arrived over 5 seconds late | n/a | 23 |
| Repeated | n/a | 0 |

- Coin-days checked: 681. Unusable (over 1% of rows lost): **0**.
- Median delay from the exchange to the data provider: 279 ms (median over coin-days).

## Live recording, first 24 hours

24 December 2026 13:32 to 25 December 13:32 (New York time), 65 coins. For held-out coins only message counts and delays are inspected.

| Check | Needed | Result |
|---|---|---|
| Time covered | 24 hours | 24.0 hours |
| Time lost in gaps | under 1% | 17 seconds (0.02%), 9 gaps, all logged |
| Coins heard from | n/a | 65 of 65 |
| Training coins usable | 28 of 30 | **30 of 30** |
| Quotes that arrived before they were sent | under 1% | 0% |

- Training coins: 4,078,182 quotes and 958,004 trades kept. No empty, crossed, repeated or out-of-order rows.
- The 9,000 trades dropped are the 30 old trades per coin that each of the 10 connections resends.
- Longest silence across the whole feed: 2.9 seconds, during the planned restart.
- Delay from the exchange to this laptop: median **346 ms**, 99th percentile 695 ms. The downloaded history's median is 279 ms.
- Disk: 0.28 GB a day.
