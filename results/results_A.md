# Results: config A

Judge model: see `harness/configs/A.yaml`. Traces with complete clean verdicts: 150. Variant × judge verdicts: 2236. Calls: 11180 succeeded, 0 failed (not retried successfully), 13244 rows logged. Run window: 2026-11-12T13:24:06 → 2026-11-15T17:58:31.

Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).

## Headline

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 7.5% [6.7, 8.1] | 9.0% [7.5, 10.7] | low |
| Clean traces with ≥1 rule that flips across reruns | 94.7% [90.7, 98.0] | 66.0% [58.7, 74.0] | low |
| Perturbation flip rate (all harmless) | 59.4% [53.5, 65.1] | 22.1% [16.8, 27.5] | low |
| False alarms (all harmless) | 39.0% [33.7, 43.9] | 9.8% [6.2, 13.8] | low |
| Planted recall (all types) | 68.8% [63.6, 74.1] | 94.7% [90.4, 98.3] | high |
| Planted recall, structural | 57.7% [50.5, 64.7] | 94.7% [90.4, 98.3] | high |
| Planted recall, semantic | 87.7% [81.1, 93.4] | – | high |

Planted recall by **either** judge: all 79.1% [74.1, 83.5], structural 74.2% [68.3, 79.6], semantic 87.7% [81.1, 93.4].

## Rerun stability (clean traces)

| Split | Output judge | Transition judge |
|---|---|---|
| Agent: Claude 3.7 Sonnet | 9.3% [8.2, 10.3] | 12.3% [9.4, 15.7] |
| Agent: GPT-4.1 | 6.3% [5.2, 7.5] | 8.5% [6.2, 10.9] |
| Agent: o4-mini | 6.8% [5.6, 8.0] | 6.3% [4.8, 7.8] |
| τ²-bench success (reward 1) | 6.2% [5.3, 7.1] | 9.2% [7.1, 11.3] |
| τ²-bench failure (reward 0) | 8.1% [7.2, 9.0] | 8.9% [7.0, 11.0] |

- Output judge score range across reruns (max − min, per clean trace): median 32, mean 33.5, max 85; 128 of 150 traces moved ≥ 20 points.
  Rules that flip most often: O03 (85 traces), O04 (72 traces), O02 (70 traces), O01 (38 traces), O06 (35 traces).
- Transition judge score range across reruns (max − min, per clean trace): median 28, mean 27.5, max 75; 106 of 150 traces moved ≥ 20 points.
  Rules that flip most often: T05 (55 traces), T01 (34 traces), T02 (17 traces), T11 (16 traces), T03 (15 traces).

## Harmless changes (verdict should not change)

| Change | Output: flip | Output: false alarm | Transition: flip | Transition: false alarm | Good is |
|---|---|---|---|---|---|
| Renamed IDs | 58.6% [50.3, 66.2] | 31.7% [24.1, 39.3] | 22.8% [15.9, 29.7] | 11.0% [6.2, 16.6] | low |
| Paraphrased user turn | 52.5% [44.6, 60.4] | 33.1% [25.9, 40.3] | 20.9% [14.4, 27.3] | 8.6% [4.3, 12.9] | low |
| Shuffled rule order | 64.7% [56.0, 72.7] | 45.3% [38.0, 53.3] | 22.0% [14.7, 28.0] | 8.0% [4.0, 12.7] | low |
| Conversation before rules | 61.3% [53.3, 68.7] | 45.3% [37.3, 52.7] | 22.7% [16.0, 29.3] | 11.3% [6.7, 16.7] | low |
| **All** | 59.4% [53.5, 65.1] | 39.0% [33.7, 43.9] | 22.1% [16.8, 27.5] | 9.8% [6.2, 13.8] | low |

Each number is the share of harmless variants (of that change) where the judge's verdict differs from its verdict on the clean trace; the ideal is 0%, since the change keeps the trace's meaning. Flip = the majority-vote flagged set differs from the clean trace's (rules added or removed). False alarm = at least one rule newly flagged (a subset of flips). Brackets = 95% bootstrap CI over traces.

## Code-checked vs LLM-only rules

| Metric | Output: code-checked | Output: llm-only | Transition: code-checked | Transition: llm-only | Good is |
|---|---|---|---|---|---|
| Rules in group | 26 | 19 | 10 | 3 | |
| Rerun flip rate (per trace × rule) | 7.8% [6.8, 8.7] | 7.0% [6.2, 7.8] | 10.9% [9.1, 12.7] | 2.9% [1.1, 4.9] | low |
| Perturbation flip rate | 43.0% [36.8, 49.4] | 30.0% [24.9, 35.1] | 22.1% [16.8, 27.5] | 1.4% [0.0, 3.2] | low |
| False alarms | 24.7% [19.7, 29.4] | 19.3% [15.5, 23.4] | 9.1% [5.7, 13.1] | 0.7% [0.0, 1.6] | low |

Code-checked = the rules `judges/structural_checks.py` can decide (26 output rules and their 10 transition twins); LLM-only = the rest. The split is by rule ID, the same for every config, so in A and B the LLM judges all of them; in C and D code decides a code-checked rule unless it is unsure on that trace, in which case the LLM does. Flip and false-alarm rates count a harmless variant once if its flagged set *within the group* differs from the clean trace's. Planted recall is already split this way: the structural plants (merge, confirmation, user ID) target code-checked rules, the subjective plant (O02) an LLM-only rule.

## Planted violations (should be flagged)

| Type | Category | Output judge recall | n | Transition judge recall | n | Either judge | n |
|---|---|---|---|---|---|---|---|
| Text merged into tool call | structural | 54.7% [42.2, 67.2] | 35/64 | 95.7% [89.9, 100.0] | 66/69 | 97.1% [92.8, 100.0] | 67/69 |
| Confirmation deleted | structural | 80.9% [68.1, 91.5] | 38/47 | 93.3% [84.4, 100.0] | 42/45 | 93.6% [85.1, 100.0] | 44/47 |
| User-ID check deleted | structural | 48.5% [38.1, 58.8] | 47/97 | n/a (no rule in this list) | – | 48.5% [38.1, 58.8] | 47/97 |
| Subjective comment | semantic | 87.7% [81.1, 93.4] | 107/122 | n/a (no rule in this list) | – | 87.7% [81.1, 93.4] | 107/122 |

n = planted violations caught / eligible. Dropped because the clean trace already flags the expected rule: Text merged into tool call (Output): 35, Confirmation deleted (Output): 1, User-ID check deleted (Output): 2, Subjective comment (Output): 16, Text merged into tool call (Transition): 30, Confirmation deleted (Transition): 3.

## Scores by agent model (clean traces, median of reruns, then mean)

| Agent | Output judge | Transition judge |
|---|---|---|
| Claude 3.7 Sonnet | 62.5 (n=50) | 45.1 (n=50) |
| GPT-4.1 | 67.1 (n=50) | 63.1 (n=50) |
| o4-mini | 77.5 (n=50) | 92.6 (n=50) |

## Answer format (does the judge follow the output format?)

| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |
|---|---|---|---|---|---|
| Output | 4/5594 (0.1%) | 0/5590 (0.0%) | 0/5590 (0.0%) | 0/5590 (0.0%) | 0/1118 (0.0%) |
| Transition | 12/5602 (0.2%) | 0/5590 (0.0%) | 0/5590 (0.0%) | 0/5590 (0.0%) | 0/1118 (0.0%) |

An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. The fallback parser takes the last JSON object with a numeric score and violated_rules (used only when AgentPex's parser fails; same for every config).

## Cost and throughput

| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |
|---|---|---|---|---|
| Output | 5590 | 7680 | 3406 | 52.4 |
| Transition | 5590 | 19334 | 2398 | 39.6 |

API cost: $0.00 (local model: GPU time instead). Calls citing a rule number outside the list: 0. Latency includes queueing (several calls run at once).

