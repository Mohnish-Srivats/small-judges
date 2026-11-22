# Hand labels: checker and judges vs human

Traces 01–15 (clean), 15 traces, 385 labelled (trace, rule) rows: 279 not applicable, 69 not violated, 37 violated. Skipped: 2 blank, 3 unsure.

Positive = the human labelled the rule *violated*; *not violated* and *not applicable* are negatives. Config verdicts are the majority vote over the reruns on the clean trace. The checker was written on the other 120 traces and frozen before labelling, so these traces are unseen. Brackets = 95% bootstrap CI over traces.

| System | Rows scored | Precision | Recall | F1 | Agreement | TP / FP / FN / TN |
|---|---|---|---|---|---|---|
| Code checker (alone) | 375 | 96.9% [88.9, 100.0] | 91.2% [81.8, 100.0] | 0.94 | 98.9% [97.6, 100.0] | 31 / 1 / 3 / 340 |
| A, output judge | 385 | 88.0% [73.7, 100.0] | 59.5% [44.4, 76.9] | 0.71 | 95.3% [93.0, 97.3] | 22 / 3 / 15 / 345 |
| A, transition judge | 150 | 78.6% [62.5, 92.6] | 78.6% [56.7, 96.3] | 0.79 | 92.0% [85.3, 96.7] | 22 / 6 / 6 / 116 |
| B, output judge | 385 | 77.8% [58.8, 93.8] | 37.8% [21.4, 57.1] | 0.51 | 93.0% [90.6, 95.3] | 14 / 4 / 23 / 344 |
| B, transition judge | 150 | 73.3% [50.0, 93.3] | 39.3% [18.8, 63.3] | 0.51 | 86.0% [80.0, 91.3] | 11 / 4 / 17 / 118 |
| C, output judge | 385 | 94.3% [86.8, 100.0] | 89.2% [81.0, 97.3] | 0.92 | 98.4% [97.1, 99.5] | 33 / 2 / 4 / 346 |
| C, transition judge | 150 | 86.2% [71.9, 100.0] | 89.3% [79.4, 100.0] | 0.88 | 95.3% [90.0, 99.3] | 25 / 4 / 3 / 118 |

Checker abstained (UNSURE, left to the LLM in C and D) on 10 rows: O01 (2), O16 (1), O30 (1), O32 (4), O39 (1), O40 (1).

Agreement is inflated by the many *not applicable* rows (easy negatives); precision and recall on the *violated* rows are the informative numbers.

## Per rule (agreement with the human, rows agreeing / rows scored)

| Rule | Human: violated | Code checker (alone) | A, output judge | A, transition judge | B, output judge | B, transition judge | C, output judge | C, transition judge |
|---|---|---|---|---|---|---|---|---|
| O01 | 3 | 11/13 | 14/15 | 12/15 | 13/15 | 14/15 | 12/15 | 12/15 |
| O03 | 14 | 15/15 | 10/15 | 13/15 | 5/15 | 7/15 | 15/15 | 15/15 |
| O04 | 9 | 14/15 | 11/15 | 13/15 | 5/15 | 7/15 | 14/15 | 14/15 |
| O07 | 0 | 15/15 | 14/15 | 14/15 | 14/15 | 14/15 | 15/15 | 15/15 |
| O08 | 0 | 14/14 | 14/14 | – | 14/14 | – | 14/14 | – |
| O09 | 0 | 15/15 | 15/15 | 14/15 | 14/15 | 14/15 | 15/15 | 15/15 |
| O10 | 1 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O12 | 0 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O13 | 0 | 14/14 | 14/14 | – | 14/14 | – | 14/14 | – |
| O14 | 0 | 14/14 | 13/14 | – | 14/14 | – | 14/14 | – |
| O15 | 0 | 14/14 | 14/14 | – | 13/14 | – | 14/14 | – |
| O16 | 0 | 14/14 | 15/15 | – | 15/15 | – | 15/15 | – |
| O20 | 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| O23 | 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| O27 | 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| O28 | 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| O29 | 0 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O30 | 1 | 14/14 | 13/15 | – | 15/15 | – | 15/15 | – |
| O32 | 2 | 11/11 | 14/15 | 12/15 | 15/15 | 13/15 | 14/15 | 12/15 |
| O33 | 5 | 15/15 | 13/15 | – | 13/15 | – | 15/15 | – |
| O36 | 0 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O38 | 0 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O39 | 0 | 14/14 | 15/15 | – | 15/15 | – | 15/15 | – |
| O40 | 2 | 13/14 | 14/15 | – | 15/15 | – | 14/15 | – |
| O42 | 0 | 15/15 | 15/15 | – | 15/15 | – | 15/15 | – |
| O44 | 0 | 14/14 | 14/14 | – | 14/14 | – | 14/14 | – |
