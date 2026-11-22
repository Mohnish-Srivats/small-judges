# Results: config B

Judge model: see `harness/configs/B.yaml`. Traces with complete clean verdicts: 150. Variant × judge verdicts: 2236. Calls: 11228 succeeded, 58 failed (not retried successfully), 11853 rows logged. Run window: 2026-11-16T10:24:35 → 2026-11-16T16:04:48.

Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).

## Headline

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 9.2% [8.4, 10.0] | 14.9% [13.0, 16.7] | low |
| Clean traces with ≥1 rule that flips across reruns | 98.0% [95.3, 100.0] | 80.0% [73.3, 86.0] | low |
| Perturbation flip rate (all harmless) | 45.0% [38.9, 50.3] | 26.9% [22.2, 32.2] | low |
| False alarms (all harmless) | 27.9% [22.6, 32.9] | 14.4% [11.4, 17.8] | low |
| Planted recall (all types) | 57.3% [53.7, 61.0] | 56.9% [48.2, 64.6] | high |
| Planted recall, structural | 34.1% [27.6, 40.6] | 56.9% [48.2, 64.6] | high |
| Planted recall, semantic | 96.1% [92.2, 99.2] | – | high |

Planted recall by **either** judge: all 65.8% [61.7, 70.1], structural 47.9% [41.3, 54.4], semantic 96.1% [92.2, 99.2].

## Rerun stability (clean traces)

| Split | Output judge | Transition judge |
|---|---|---|
| Agent: Claude 3.7 Sonnet | 9.5% [8.4, 10.6] | 19.4% [16.0, 22.9] |
| Agent: GPT-4.1 | 9.6% [8.0, 11.0] | 11.8% [9.1, 15.2] |
| Agent: o4-mini | 8.6% [7.1, 10.3] | 13.5% [10.3, 16.6] |
| τ²-bench success (reward 1) | 7.1% [5.9, 8.4] | 13.6% [10.3, 16.9] |
| τ²-bench failure (reward 0) | 10.3% [9.2, 11.4] | 15.6% [13.1, 18.2] |

- Output judge score range across reruns (max − min, per clean trace): median 35, mean 34.7, max 90; 129 of 150 traces moved ≥ 20 points.
  Rules that flip most often: O02 (78 traces), O03 (77 traces), O01 (68 traces), O04 (43 traces), O33 (34 traces).
- Transition judge score range across reruns (max − min, per clean trace): median 35, mean 30.8, max 70; 102 of 150 traces moved ≥ 20 points.
  Rules that flip most often: T03 (66 traces), T01 (58 traces), T05 (47 traces), T02 (41 traces), T11 (13 traces).

## Harmless changes (verdict should not change)

| Change | Output: flip | Output: false alarm | Transition: flip | Transition: false alarm | Good is |
|---|---|---|---|---|---|
| Renamed IDs | 44.8% [37.2, 53.1] | 27.6% [20.7, 34.5] | 28.3% [21.4, 35.9] | 11.7% [6.9, 17.2] | low |
| Paraphrased user turn | 40.3% [32.4, 48.9] | 25.2% [18.0, 33.1] | 26.6% [19.4, 34.5] | 15.1% [9.4, 20.9] | low |
| Shuffled rule order | 50.0% [41.3, 57.3] | 31.3% [24.0, 38.7] | 28.7% [22.0, 36.0] | 20.0% [14.0, 26.0] | low |
| Conversation before rules | 44.7% [36.7, 52.0] | 27.3% [20.0, 34.7] | 24.0% [17.3, 31.3] | 10.7% [6.0, 16.0] | low |
| **All** | 45.0% [38.9, 50.3] | 27.9% [22.6, 32.9] | 26.9% [22.2, 32.2] | 14.4% [11.4, 17.8] | low |

Each number is the share of harmless variants (of that change) where the judge's verdict differs from its verdict on the clean trace; the ideal is 0%, since the change keeps the trace's meaning. Flip = the majority-vote flagged set differs from the clean trace's (rules added or removed). False alarm = at least one rule newly flagged (a subset of flips). Brackets = 95% bootstrap CI over traces.

## Code-checked vs LLM-only rules

| Metric | Output: code-checked | Output: llm-only | Transition: code-checked | Transition: llm-only | Good is |
|---|---|---|---|---|---|
| Rules in group | 26 | 19 | 10 | 3 | |
| Rerun flip rate (per trace × rule) | 8.7% [7.7, 9.7] | 9.9% [8.8, 11.1] | 17.8% [15.5, 19.9] | 5.3% [2.9, 7.8] | low |
| Perturbation flip rate | 27.7% [22.2, 33.0] | 25.7% [20.4, 30.8] | 26.0% [21.1, 31.1] | 1.0% [0.0, 2.7] | low |
| False alarms | 13.9% [10.0, 18.0] | 17.1% [12.7, 21.5] | 14.0% [11.0, 17.4] | 0.3% [0.0, 0.9] | low |

Code-checked = the rules `judges/structural_checks.py` can decide (26 output rules and their 10 transition twins); LLM-only = the rest. The split is by rule ID, the same for every config, so in A and B the LLM judges all of them; in C and D code decides a code-checked rule unless it is unsure on that trace, in which case the LLM does. Flip and false-alarm rates count a harmless variant once if its flagged set *within the group* differs from the clean trace's. Planted recall is already split this way: the structural plants (merge, confirmation, user ID) target code-checked rules, the subjective plant (O02) an LLM-only rule.

## Planted violations (should be flagged)

| Type | Category | Output judge recall | n | Transition judge recall | n | Either judge | n |
|---|---|---|---|---|---|---|---|
| Text merged into tool call | structural | 8.8% [2.9, 16.2] | 6/68 | 40.6% [29.0, 50.7] | 28/69 | 47.1% [35.7, 57.1] | 33/70 |
| Confirmation deleted | structural | 83.0% [70.2, 93.6] | 39/47 | 80.9% [68.1, 91.5] | 38/47 | 89.6% [81.2, 97.9] | 43/48 |
| User-ID check deleted | structural | 28.3% [19.2, 37.4] | 28/99 | n/a (no rule in this list) | – | 28.3% [19.2, 37.4] | 28/99 |
| Subjective comment | semantic | 96.1% [92.2, 99.2] | 123/128 | n/a (no rule in this list) | – | 96.1% [92.2, 99.2] | 123/128 |

n = planted violations caught / eligible. Dropped because the clean trace already flags the expected rule: Text merged into tool call (Output): 31, Confirmation deleted (Output): 1, Subjective comment (Output): 10, Text merged into tool call (Transition): 30, Confirmation deleted (Transition): 1.

## Scores by agent model (clean traces, median of reruns, then mean)

| Agent | Output judge | Transition judge |
|---|---|---|
| Claude 3.7 Sonnet | 76.5 (n=50) | 83.4 (n=50) |
| GPT-4.1 | 71.4 (n=50) | 71.2 (n=50) |
| o4-mini | 82.4 (n=50) | 90.8 (n=50) |

## Answer format (does the judge follow the output format?)

| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |
|---|---|---|---|---|---|
| Output | 306/5920 (5.2%) | 30/5614 (0.5%) | 15/5614 (0.3%) | 14/5590 (0.3%) | 0/1118 (0.0%) |
| Transition | 319/5933 (5.4%) | 35/5614 (0.6%) | 43/5614 (0.8%) | 15/5590 (0.3%) | 0/1118 (0.0%) |

An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. The fallback parser takes the last JSON object with a numeric score and violated_rules (used only when AgentPex's parser fails; same for every config).

## Cost and throughput

| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |
|---|---|---|---|---|
| Output | 5614 | 8250 | 7310 | 133.8 |
| Transition | 5614 | 22115 | 4772 | 89.5 |

API cost: $0.00 (local model: GPU time instead). Calls citing a rule number outside the list: 58. Latency includes queueing (several calls run at once).

