# Detailed analysis

This is the companion to the [main README](../README.md). It holds the statistics behind the
headline numbers: confidence intervals, significance tests, breakdowns by rule group and by
type of harmless edit, a closer look at the human-label comparison, and a fourth judge (**D**)
that the main README leaves out.

The tables here are built from the saved judge outputs by the scripts in this folder:

| Script | Output |
|---|---|
| `metrics.py --config X` | `results/results_X.md`: every metric for one judge, with CIs |
| `score_labels.py --configs A B C D` | `results/hand_labels.md`: every judge against the human labels, per rule |
| `plots.py` | `results/figures/`: the poster figures |
| `bootstrap.py` | the confidence-interval and paired-test code used by all of the above |

---

## 1. What the numbers in brackets mean

Every percentage below comes with a **95% confidence interval** in brackets: the range the
true value probably falls in. For example, **59.4% [53.5, 65.1]** means the judge's verdict
changed after a harmless edit 59.4% of the time on our 150 conversations; with a different set
of conversations it would most likely land between 53.5% and 65.1%.

**How they are computed (bootstrap, 1,000 resamples):**
1. Draw 150 conversations at random from our 150, with repeats allowed.
2. Recompute the metric on that new set.
3. Repeat 1,000 times.
4. Drop the lowest 2.5% and highest 2.5% of the results; the remaining range is the interval.

All versions of one conversation move together, so the interval reflects how much the result
depends on *which conversations* we happened to test.

**Comparing two judges (paired test).** To decide whether judge X is really better than judge Y,
we resample the *same* conversations for both in each round and compute the difference. If the
95% interval of that difference excludes zero, the difference is **significant** (a real
effect, not noise). This is the rule fixed in our proposal: a difference counts as real only
when its 95% confidence interval excludes zero.

**Narrow vs wide intervals.** Planted-violation numbers rest on 150 conversations and have
intervals of roughly ±5–8 points. Human-label numbers rest on 15 conversations and have
intervals of ±10–20 points, so they are a check, not a precise measurement.

---

## 2. The four judges

| Judge | Model | Code checks | In the main README |
|---|---|---|---|
| A | gpt-oss-120b (large, LLM only) | no | yes |
| B | Qwen3.5-9B (small, LLM only) | no | yes |
| C | Qwen3.5-9B + code checks (our hybrid) | yes | yes |
| **D** | gpt-oss-120b + code checks | yes | **no** |

D adds the same code checks to the large model. It answers a side question: do the code
checks help even a strong judge? It is left out of the main story, which is about whether a
*small* judge can be trusted. Same rules, prompts, test files, temperature (1.0), 5 reruns and
code-check settings as C.

---

## 3. Headline numbers with confidence intervals

*Output* = the output judge, which checks what the agent says and does (45 rules); *transition* = the transition judge, which checks the
order of its actions (13 rules).

| Metric | Good is | A: 120B | B: 9B | C: 9B + code | D: 120B + code |
|---|---|---|---|---|---|
| Rerun flip rate, output | low | 7.5% [6.7, 8.1] | 9.2% [8.4, 10.0] | 6.2% [5.6, 6.8] | 4.1% [3.7, 4.5] |
| Rerun flip rate, transition | low | 9.0% [7.5, 10.7] | 14.9% [13.0, 16.7] | 6.8% [5.4, 8.2] | 3.5% [2.7, 4.4] |
| Conversations with ≥1 rule flipping on reruns, output | low | 94.7% | 98.0% | 94.0% | 90.7% |
| Harmless-change flip rate, output | low | 59.4% [53.5, 65.1] | 45.0% [38.9, 50.3] | 51.5% [45.8, 56.7] | 41.6% [36.1, 46.7] |
| Harmless-change flip rate, transition | low | 22.1% [16.8, 27.5] | 26.9% [22.2, 32.2] | 14.2% [10.0, 19.0] | 14.6% [10.3, 19.2] |
| False alarms, output | low | 39.0% [33.7, 43.9] | 27.9% [22.6, 32.9] | 31.5% [26.2, 37.0] | 27.2% [22.6, 32.3] |
| False alarms, transition | low | 9.8% [6.2, 13.8] | 14.4% [11.4, 17.8] | 6.5% [4.1, 9.4] | 7.2% [4.4, 10.3] |
| Planted recall, structural | high | 57.7% [50.5, 64.7] | 34.1% [27.6, 40.6] | 80.1% [74.5, 85.0] | 81.8% [76.3, 86.7] |
| Planted recall, semantic | high | 87.7% [81.1, 93.4] | 96.1% [92.2, 99.2] | 100% [100, 100] | 98.2% [95.5, 100] |
| Planted recall, transition | high | 94.7% [90.4, 98.3] | 56.9% [48.2, 64.6] | 94.8% [90.7, 98.3] | 93.9% [89.0, 98.2] |
| Calls with no usable answer (of 11,180) | low | 0 | 29 | 26 | 0 |

Rerun score swing (0–100 scale, median over clean conversations, output judge): A 32 points,
B 35 points.

## 4. Significance tests (paired differences)

Each cell is the difference in percentage points with its 95% interval. **Bold** = significant
(interval excludes zero). For flip rates and false alarms, negative is better; for recall,
positive is better.

| Metric | C − B (code checks, small model) | C − A (small hybrid vs large) | D − A (code checks, large model) |
|---|---|---|---|
| Rerun flips, output | **−3.0 [−3.8, −2.2]** | **−1.3 [−2.0, −0.5]** | **−3.4 [−4.0, −2.7]** |
| Rerun flips, transition | **−8.2 [−10.2, −6.0]** | **−2.3 [−4.2, −0.4]** | **−5.5 [−6.9, −4.2]** |
| Harmless-change flips, output | +6.5 [−0.5, +13.5] | **−7.9 [−14.8, −1.2]** | **−17.8 [−24.1, −11.3]** |
| Harmless-change flips, transition | **−12.7 [−18.5, −6.5]** | **−7.9 [−14.2, −1.2]** | **−7.5 [−13.3, −1.2]** |
| False alarms, output | +3.6 [−2.9, +9.9] | **−7.5 [−14.7, −0.3]** | **−11.8 [−18.5, −5.1]** |
| False alarms, transition | **−7.9 [−12.0, −4.2]** | −3.3 [−8.0, +1.2] | −2.6 [−7.2, +1.9] |
| Planted recall, structural | **+46.0 [+38.5, +53.0]** | **+22.3 [+14.5, +29.2]** | **+24.2 [+16.8, +31.8]** |
| Planted recall, semantic | **+4.7 [+0.9, +9.3]** | **+11.2 [+5.1, +17.3]** | **+8.7 [+3.9, +14.6]** |
| Planted recall, transition | **+38.3 [+29.3, +47.3]** | +0.1 [−4.5, +4.7] | −0.8 [−5.3, +3.4] |

**Abandon rules (fixed before the runs):**

| Test | Rule | Result |
|---|---|---|
| C vs B | C beats B by ≥5 points of planted recall or ≥2 points of flip rate | **Passed** (+46 structural recall, −3 to −8 rerun flips) |
| C vs A | C beats A by ≥5 points of planted recall or ≥2 points of flip rate | **Passed** (+18 recall overall, −8 harmless-change flips) |
| D vs A | D loses ≤5 points of recall and gains ≤2 points on any flip or false-alarm rate | **Passed** (every metric better or equal; order recall −0.8, not significant) |

The only places where adding code checks looked worse are C − B on the output judge's
harmless-change flips (+6.5) and false alarms (+3.6). Neither is significant; both come from
the side effect in section 6.

## 5. Harmless changes by type

Share of harmless versions whose verdict differs from the original, output judge (transition judge
in brackets).

| Harmless edit | A: 120B | B: 9B | C: 9B + code | D: 120B + code |
|---|---|---|---|---|
| Renamed IDs | 58.6% (22.8%) | 44.8% (28.3%) | 51.0% (15.2%) | 42.1% (15.2%) |
| Reworded customer message | 52.5% (20.9%) | 40.3% (26.6%) | 51.8% (10.8%) | 39.6% (15.8%) |
| Shuffled rule order | 64.7% (22.0%) | 50.0% (28.7%) | 50.7% (15.3%) | 40.7% (14.7%) |
| Conversation before rules | 61.3% (22.7%) | 44.7% (24.0%) | 52.7% (15.3%) | 44.0% (12.7%) |
| **All** | 59.4% (22.1%) | 45.0% (26.9%) | 51.5% (14.2%) | 41.6% (14.6%) |

C and D change their verdict less often than A on every type of edit. The layout edits
(shuffled rules, conversation first) move A the most, though they change nothing about the
conversation.

## 6. Code-checked rules vs rules left to the LLM

The 26 output rules the code can check (plus their 10 transition-rule twins) vs the remaining
rules. The split is by rule, the same for every judge, so A and B are split the same way even
though their LLM judges every rule.

| Output judge | A: 120B | B: 9B | C: 9B + code | D: 120B + code |
|---|---|---|---|---|
| **Code-checked rules (26)** | | | | |
| Rerun flip rate | 7.8% | 8.7% | 1.4% | 0.9% |
| Harmless-change flip rate | 43.0% | 27.7% | 7.4% | 7.4% |
| False alarms | 24.7% | 13.9% | 2.9% | 5.1% |
| **Rules left to the LLM (19)** | | | | |
| Rerun flip rate | 7.0% | 9.9% | 12.8% | 8.5% |
| Harmless-change flip rate | 30.0% | 25.7% | 47.4% | 37.7% |
| False alarms | 19.3% | 17.1% | 29.8% | 23.6% |

**The side effect.** On the rules left to the LLM, both hybrid judges get *less* stable than
their LLM-only counterparts: D − A on those rules is +7.7 points of harmless-change flips
([+1.5, +13.6], significant). Most of it is one rule, *do not invent information or give
opinions* (O02). Given a shorter rule list, both models report it far more often:

| Original conversations (of 150) where the "no opinions" rule is… | A | D | B | C |
|---|---|---|---|---|
| flagged by majority vote | 17 | 30 | 12 | 33 |
| flagged on some reruns but not others | 70 | 89 | 78 | 95 |

Because it happens with both models, it comes from the hybrid design (a shorter rule list),
not from one model. It also inflates C's and D's recall on planted opinions. Overall, the gain
on the code-checked rules is much larger than this loss.

## 7. Human labels in detail

| Judge | Rows scored | Precision | Recall | F1 | Found / false flags / missed |
|---|---|---|---|---|---|
| Code checks alone (no LLM) | 375 | 96.9% [88.9, 100] | 91.2% [81.8, 100] | 0.94 | 31 / 1 / 3 |
| A: 120B | 385 | 88.0% [73.7, 100] | 59.5% [44.4, 76.9] | 0.71 | 22 / 3 / 15 |
| B: 9B | 385 | 77.8% [58.8, 93.8] | 37.8% [21.4, 57.1] | 0.51 | 14 / 4 / 23 |
| C: 9B + code | 385 | 94.3% [86.8, 100] | 89.2% [81.0, 97.3] | 0.92 | 33 / 2 / 4 |
| D: 120B + code | 385 | 97.1% [90.3, 100] | 91.9% [82.9, 100] | 0.94 | 34 / 1 / 3 |

Output judge. The transition judge, scored on the 10 transition rules that repeat output rules, shows
the same pattern: F1 A 0.79, B 0.51, C 0.88, D 0.93.

- **Code checks alone vs C.** The code answers "unsure" on 10 of the 385 rows, so it is scored
  on the other 375. On those 375, C's answer is identical to the code's on every row; the 10
  unsure rows go to C's LLM, which gets 8 right. So the code-alone score skips the hardest
  rows, and C's is the fairer number for a complete judge.
- **Where A and B lose.** Most misses are on "do not talk to the customer in the same message
  as an action", which the human marked broken in 14 of 15 conversations. Agreement with the
  human on that rule: B 5/15, A 10–13/15, C 14–15/15.
- **Code vs human.** They disagree on 4 of 375 rows.
- **Caveat.** The labelling guide was written alongside the code checks, so the labeller and
  the code share one reading of each rule. The conversations were new to the code; the rule
  definitions were not. The code was not changed after labelling.

Per-rule detail: `results/hand_labels.md`.

## 8. Compute for D

D ran on 4× NVIDIA H200 (141 GB), one model copy per GPU, with the same model weights and
kernels as A: 148M tokens read + 24M written, ~18 calls per minute per GPU, 2.6 hours in total
(~10 H200-hours). It writes fewer tokens per call than A (2.8k vs 3.4k on the output judge),
likely because its LLM has fewer rules to reason about.

## 9. What is not measured yet

- **Rerun noise inside the harmless-change numbers.** Two majority votes over 5 reruns can
  differ by chance alone, so part of every harmless-change flip rate is rerun noise. Splitting
  each original conversation's reruns into two groups and comparing them would measure this
  floor.
- **Temperature.** All judges ran at 1.0, as in AgentPex; a temperature-0 run would show how
  much of the instability comes from sampling.
