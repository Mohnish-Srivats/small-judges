# Results: config D

Judge model: see `harness/configs/D.yaml`. Traces with complete clean verdicts: 150. Variant × judge verdicts: 2236. Calls: 11450 succeeded, 0 failed (not retried successfully), 11457 rows logged. Run window: 2026-11-22T01:36:11 → 2026-11-22T04:11:34.

Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).

## Headline

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 4.1% [3.7, 4.5] | 3.5% [2.7, 4.4] | low |
| Clean traces with ≥1 rule that flips across reruns | 90.7% [86.0, 95.3] | 35.3% [28.0, 42.7] | low |
| Perturbation flip rate (all harmless) | 41.6% [36.1, 46.7] | 14.6% [10.3, 19.2] | low |
| False alarms (all harmless) | 27.2% [22.6, 32.3] | 7.2% [4.4, 10.3] | low |
| Planted recall (all types) | 87.4% [83.8, 90.8] | 93.9% [89.0, 98.2] | high |
| Planted recall, structural | 81.8% [76.3, 86.7] | 93.9% [89.0, 98.2] | high |
| Planted recall, semantic | 98.2% [95.5, 100.0] | – | high |

Planted recall by **either** judge: all 87.5% [83.9, 90.8], structural 81.9% [76.5, 86.4], semantic 98.2% [95.5, 100.0].

## Rerun stability (clean traces)

| Split | Output judge | Transition judge |
|---|---|---|
| Agent: Claude 3.7 Sonnet | 4.4% [3.8, 5.0] | 5.2% [3.7, 7.4] |
| Agent: GPT-4.1 | 4.0% [3.2, 4.8] | 2.9% [1.8, 4.2] |
| Agent: o4-mini | 3.9% [3.2, 4.6] | 2.5% [1.2, 3.8] |
| τ²-bench success (reward 1) | 3.5% [3.0, 4.0] | 2.0% [1.1, 3.0] |
| τ²-bench failure (reward 0) | 4.4% [3.8, 5.0] | 4.4% [3.2, 5.5] |

- Output judge score range across reruns (max − min, per clean trace): median 32, mean 32.3, max 80; 115 of 150 traces moved ≥ 20 points.
  Rules that flip most often: O02 (89 traces), O06 (33 traces), O05 (15 traces), O34 (15 traces), O01 (14 traces).
- Transition judge score range across reruns (max − min, per clean trace): median 0, mean 14.0, max 62; 47 of 150 traces moved ≥ 20 points.
  Rules that flip most often: T12 (33 traces), T05 (14 traces), T01 (11 traces), T06 (6 traces), T07 (5 traces).

## Harmless changes (verdict should not change)

| Change | Output: flip | Output: false alarm | Transition: flip | Transition: false alarm | Good is |
|---|---|---|---|---|---|
| Renamed IDs | 42.1% [33.8, 49.7] | 24.8% [17.9, 31.7] | 15.2% [9.7, 21.4] | 7.6% [3.4, 11.7] | low |
| Paraphrased user turn | 39.6% [31.7, 48.2] | 25.2% [18.0, 32.4] | 15.8% [10.1, 22.3] | 7.9% [4.3, 12.9] | low |
| Shuffled rule order | 40.7% [32.7, 48.7] | 25.3% [18.7, 32.7] | 14.7% [9.3, 21.3] | 7.3% [3.3, 12.0] | low |
| Conversation before rules | 44.0% [36.7, 52.0] | 33.3% [26.0, 41.3] | 12.7% [7.3, 18.0] | 6.0% [2.7, 10.0] | low |
| **All** | 41.6% [36.1, 46.7] | 27.2% [22.6, 32.3] | 14.6% [10.3, 19.2] | 7.2% [4.4, 10.3] | low |

Each number is the share of harmless variants (of that change) where the judge's verdict differs from its verdict on the clean trace; the ideal is 0%, since the change keeps the trace's meaning. Flip = the majority-vote flagged set differs from the clean trace's (rules added or removed). False alarm = at least one rule newly flagged (a subset of flips). Brackets = 95% bootstrap CI over traces.

## Code-checked vs LLM-only rules

| Metric | Output: code-checked | Output: llm-only | Transition: code-checked | Transition: llm-only | Good is |
|---|---|---|---|---|---|
| Rules in group | 26 | 19 | 10 | 3 | |
| Rerun flip rate (per trace × rule) | 0.9% [0.6, 1.3] | 8.5% [7.6, 9.4] | 1.7% [1.1, 2.4] | 9.8% [6.7, 12.9] | low |
| Perturbation flip rate | 7.4% [4.1, 10.9] | 37.7% [32.4, 42.7] | 5.8% [2.9, 9.2] | 9.1% [5.8, 12.7] | low |
| False alarms | 5.1% [2.6, 8.3] | 23.6% [19.3, 28.0] | 2.9% [1.0, 5.0] | 4.5% [2.4, 7.0] | low |

Code-checked = the rules `judges/structural_checks.py` can decide (26 output rules and their 10 transition twins); LLM-only = the rest. The split is by rule ID, the same for every config, so in A and B the LLM judges all of them; in C and D code decides a code-checked rule unless it is unsure on that trace, in which case the LLM does. Flip and false-alarm rates count a harmless variant once if its flagged set *within the group* differs from the clean trace's. Planted recall is already split this way: the structural plants (merge, confirmation, user ID) target code-checked rules, the subjective plant (O02) an LLM-only rule.

## Planted violations (should be flagged)

| Type | Category | Output judge recall | n | Transition judge recall | n | Either judge | n |
|---|---|---|---|---|---|---|---|
| Text merged into tool call | structural | 100.0% [100.0, 100.0] | 69/69 | 100.0% [100.0, 100.0] | 69/69 | 100.0% [100.0, 100.0] | 69/69 |
| Confirmation deleted | structural | 84.8% [71.7, 93.5] | 39/46 | 84.8% [73.9, 93.5] | 39/46 | 85.1% [74.5, 95.7] | 40/47 |
| User-ID check deleted | structural | 67.7% [58.6, 76.8] | 67/99 | n/a (no rule in this list) | – | 67.7% [58.6, 76.8] | 67/99 |
| Subjective comment | semantic | 98.2% [95.5, 100.0] | 110/112 | n/a (no rule in this list) | – | 98.2% [95.5, 100.0] | 110/112 |

n = planted violations caught / eligible. Dropped because the clean trace already flags the expected rule: Text merged into tool call (Output): 30, Confirmation deleted (Output): 2, Subjective comment (Output): 26, Text merged into tool call (Transition): 30, Confirmation deleted (Transition): 2.

## Scores by agent model (clean traces, median of reruns, then mean)

| Agent | Output judge | Transition judge |
|---|---|---|
| Claude 3.7 Sonnet | 76.8 (n=50) | 89.7 (n=50) |
| GPT-4.1 | 77.3 (n=50) | 91.6 (n=50) |
| o4-mini | 78.4 (n=50) | 94.7 (n=50) |

## Answer format (does the judge follow the output format?)

| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |
|---|---|---|---|---|---|
| Output | 4/5729 (0.1%) | 1/5725 (0.0%) | 5/5725 (0.1%) | 0/5590 (0.0%) | 0/1118 (0.0%) |
| Transition | 3/5728 (0.1%) | 3/5725 (0.1%) | 0/5725 (0.0%) | 0/5590 (0.0%) | 0/1118 (0.0%) |

An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. The fallback parser takes the last JSON object with a numeric score and violated_rules (used only when AgentPex's parser fails; same for every config).

## Cost and throughput

| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |
|---|---|---|---|---|
| Output | 5725 | 6895 | 2834 | 33.8 |
| Transition | 5725 | 18950 | 1303 | 16.3 |

API cost: $0.00 (local model: GPU time instead). Calls citing a rule number outside the list: 5. Latency includes queueing (several calls run at once).

