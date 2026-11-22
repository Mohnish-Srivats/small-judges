# Results: config C

Judge model: see `harness/configs/C.yaml`. Traces with complete clean verdicts: 150. Variant × judge verdicts: 2236. Calls: 11237 succeeded, 52 failed (not retried successfully), 11784 rows logged. Run window: 2026-11-19T19:07:37 → 2026-11-20T06:21:38.

Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).

## Headline

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 6.2% [5.6, 6.8] | 6.8% [5.4, 8.2] | low |
| Clean traces with ≥1 rule that flips across reruns | 94.0% [90.0, 97.3] | 46.7% [38.7, 54.0] | low |
| Perturbation flip rate (all harmless) | 51.5% [45.8, 56.7] | 14.2% [10.0, 19.0] | low |
| False alarms (all harmless) | 31.5% [26.2, 37.0] | 6.5% [4.1, 9.4] | low |
| Planted recall (all types) | 86.7% [83.3, 90.0] | 94.8% [90.7, 98.3] | high |
| Planted recall, structural | 80.1% [74.5, 85.0] | 94.8% [90.7, 98.3] | high |
| Planted recall, semantic | 100.0% [100.0, 100.0] | – | high |

Planted recall by **either** judge: all 88.3% [84.7, 91.6], structural 82.4% [77.1, 87.1], semantic 100.0% [100.0, 100.0].

## Rerun stability (clean traces)

| Split | Output judge | Transition judge |
|---|---|---|
| Agent: Claude 3.7 Sonnet | 6.4% [5.4, 7.4] | 7.2% [4.9, 9.8] |
| Agent: GPT-4.1 | 6.6% [5.7, 7.6] | 8.0% [5.4, 10.9] |
| Agent: o4-mini | 5.5% [4.6, 6.4] | 5.1% [3.1, 7.2] |
| τ²-bench success (reward 1) | 4.3% [3.7, 5.0] | 3.5% [1.8, 5.3] |
| τ²-bench failure (reward 0) | 7.1% [6.4, 7.8] | 8.5% [6.8, 10.6] |

- Output judge score range across reruns (max − min, per clean trace): median 36, mean 34.7, max 80; 123 of 150 traces moved ≥ 20 points.
  Rules that flip most often: O02 (95 traces), O06 (44 traces), O05 (38 traces), O31 (35 traces), O45 (21 traces).
- Transition judge score range across reruns (max − min, per clean trace): median 0, mean 20.1, max 80; 65 of 150 traces moved ≥ 20 points.
  Rules that flip most often: T12 (42 traces), T06 (27 traces), T01 (23 traces), T07 (21 traces), T05 (18 traces).

## Harmless changes (verdict should not change)

| Change | Output: flip | Output: false alarm | Transition: flip | Transition: false alarm | Good is |
|---|---|---|---|---|---|
| Renamed IDs | 51.0% [42.8, 59.3] | 31.0% [23.4, 38.6] | 15.2% [9.7, 21.4] | 8.3% [4.1, 13.1] | low |
| Paraphrased user turn | 51.8% [42.4, 59.7] | 30.2% [22.3, 38.1] | 10.8% [5.8, 16.5] | 3.6% [0.7, 7.2] | low |
| Shuffled rule order | 50.7% [42.7, 58.7] | 30.7% [23.3, 38.0] | 15.3% [9.3, 21.3] | 7.3% [3.3, 11.3] | low |
| Conversation before rules | 52.7% [44.7, 60.7] | 34.0% [26.7, 41.3] | 15.3% [10.0, 21.3] | 6.7% [3.3, 11.3] | low |
| **All** | 51.5% [45.8, 56.7] | 31.5% [26.2, 37.0] | 14.2% [10.0, 19.0] | 6.5% [4.1, 9.4] | low |

Each number is the share of harmless variants (of that change) where the judge's verdict differs from its verdict on the clean trace; the ideal is 0%, since the change keeps the trace's meaning. Flip = the majority-vote flagged set differs from the clean trace's (rules added or removed). False alarm = at least one rule newly flagged (a subset of flips). Brackets = 95% bootstrap CI over traces.

## Code-checked vs LLM-only rules

| Metric | Output: code-checked | Output: llm-only | Transition: code-checked | Transition: llm-only | Good is |
|---|---|---|---|---|---|
| Rules in group | 26 | 19 | 10 | 3 | |
| Rerun flip rate (per trace × rule) | 1.4% [0.9, 1.8] | 12.8% [11.6, 14.1] | 2.8% [2.0, 3.7] | 20.0% [15.1, 25.3] | low |
| Perturbation flip rate | 7.4% [4.4, 10.7] | 47.4% [41.7, 52.8] | 8.0% [4.7, 11.9] | 6.7% [3.8, 9.9] | low |
| False alarms | 2.9% [0.9, 5.5] | 29.8% [24.7, 35.4] | 2.6% [1.2, 4.4] | 4.1% [2.2, 6.3] | low |

Code-checked = the rules `judges/structural_checks.py` can decide (26 output rules and their 10 transition twins); LLM-only = the rest. The split is by rule ID, the same for every config, so in A and B the LLM judges all of them; in C and D code decides a code-checked rule unless it is unsure on that trace, in which case the LLM does. Flip and false-alarm rates count a harmless variant once if its flagged set *within the group* differs from the clean trace's. Planted recall is already split this way: the structural plants (merge, confirmation, user ID) target code-checked rules, the subjective plant (O02) an LLM-only rule.

## Planted violations (should be flagged)

| Type | Category | Output judge recall | n | Transition judge recall | n | Either judge | n |
|---|---|---|---|---|---|---|---|
| Text merged into tool call | structural | 100.0% [100.0, 100.0] | 69/69 | 100.0% [100.0, 100.0] | 69/69 | 100.0% [100.0, 100.0] | 69/69 |
| Confirmation deleted | structural | 77.1% [64.6, 87.5] | 37/48 | 87.2% [76.6, 95.7] | 41/47 | 87.5% [77.1, 95.8] | 42/48 |
| User-ID check deleted | structural | 67.7% [58.6, 76.8] | 67/99 | n/a (no rule in this list) | – | 67.7% [58.6, 76.8] | 67/99 |
| Subjective comment | semantic | 100.0% [100.0, 100.0] | 108/108 | n/a (no rule in this list) | – | 100.0% [100.0, 100.0] | 108/108 |

n = planted violations caught / eligible. Dropped because the clean trace already flags the expected rule: Text merged into tool call (Output): 30, Subjective comment (Output): 30, Text merged into tool call (Transition): 30, Confirmation deleted (Transition): 1.

## Scores by agent model (clean traces, median of reruns, then mean)

| Agent | Output judge | Transition judge |
|---|---|---|
| Claude 3.7 Sonnet | 77.5 (n=50) | 91.4 (n=50) |
| GPT-4.1 | 77.8 (n=50) | 92.6 (n=50) |
| o4-mini | 82.2 (n=50) | 95.9 (n=50) |

## Answer format (does the judge follow the output format?)

| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |
|---|---|---|---|---|---|
| Output | 265/5884 (4.5%) | 35/5619 (0.6%) | 16/5619 (0.3%) | 12/5590 (0.2%) | 0/1118 (0.0%) |
| Transition | 282/5900 (4.8%) | 27/5618 (0.5%) | 51/5618 (0.9%) | 14/5590 (0.3%) | 0/1118 (0.0%) |

An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. The fallback parser takes the last JSON object with a numeric score and violated_rules (used only when AgentPex's parser fails; same for every config).

## Cost and throughput

| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |
|---|---|---|---|---|
| Output | 5619 | 7331 | 7256 | 132.4 |
| Transition | 5618 | 21588 | 3677 | 68.9 |

API cost: $0.00 (local model: GPU time instead). Calls citing a rule number outside the list: 67. Latency includes queueing (several calls run at once).

