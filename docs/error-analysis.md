# Error analysis: which fraud does the champion miss?

LightGBM champion, test period (Mar-Jun 2020), cost-based threshold 0.013.
Regenerate the numbers with `uv run python -m fraud_detection.model.errors`
(writes `reports/error_analysis.md`).

## Summary

The model catches **1,528 of 1,607 frauds (95%)**. The **79 it misses cost $12,212**, and
they look alike: **small, in the daytime, in low-volume categories**. The median missed
fraud is **$20.79**; the median caught fraud is **$534**.

## Where the misses are

| Breakdown | Weakest groups | Recall | Strongest groups | Recall |
| --- | --- | --- | --- | --- |
| Time of day | afternoon, evening | 72% | night (22:00-04:00) | 98% |
| Amount | $50-200, < $50 | 74%, 86% | > $1,000, $500-1,000 | 100%, 99% |
| Category | travel, food_dining, health_fitness | 68-73% | shopping_net, shopping_pos | 100% |

## Why

1. **Night is the model's strongest clue.** 1,357 of 1,607 test frauds happen at night, so
   the model leans on `is_night` and `hour`. Daytime fraud lacks that clue and looks like a
   normal purchase.
2. **Small amounts are cheap to miss, by design.** The threshold minimises cost: a $20
   miss costs $20, while flagging every $20 purchase would bring thousands of $5 false
   alarms. Most misses are a deliberate trade-off, not a bug.
3. **Rare categories give the model few examples.** Travel has 19 frauds in the test
   period; shopping_net has 360.
4. **The money is in a few larger misses.** 8 frauds between $500 and $1,000 account for
   $6,360, about half of the money lost. They are the misses worth chasing.

## What to try next

| Idea | Why it should help | Risk |
| --- | --- | --- |
| Card history features: transactions in the last hour or day, amount vs the card's own average | Fraud often comes in bursts on one card; a normal-looking $600 is unusual for a card that spends $40 | Must only use the card's past, or it leaks |
| Category-specific thresholds | Rare categories need a lower threshold to reach the same recall | More thresholds to maintain and monitor |
| Confirm the $5 review cost | The threshold, and so every small-fraud miss, depends on it | It's an assumption until the business confirms it |

## PyTorch challenger vs LightGBM

The challenger (test PR-AUC 0.72, recall 85%, cost $43,949) misses more than LightGBM
(0.76, 95%, $32,387) on the same split, features and threshold method. LightGBM stays
champion. A network would need the card history features above, or much more tuning, to
compete on tabular data like this.
