# Results: config B

Judge model: see `harness/configs/B.yaml`. Traces with complete clean verdicts: 148. Variant × judge verdicts: 2213. Calls: 10561 succeeded, 1581 failed (not retried successfully), 13929 rows logged. Run window: 2026-11-15T19:50:58 → 2026-11-16T06:39:32.

Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).

## Headline

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 79.2% [75.4, 82.7] | 89.0% [86.4, 91.3] | low |
| Clean traces with ≥1 rule that flips across reruns | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | low |
| Perturbation flip rate (all harmless) | 99.1% [98.2, 99.8] | 99.8% [99.5, 100.0] | low |
| False alarms (all harmless) | 83.7% [80.4, 86.9] | 83.9% [79.9, 87.4] | low |
| Planted recall (all types) | 20.3% [15.8, 24.9] | 43.2% [29.4, 60.0] | high |
| Planted recall, structural | 27.7% [21.3, 34.8] | 43.2% [29.4, 60.0] | high |
| Planted recall, semantic | 11.8% [6.7, 18.5] | – | high |

Planted recall by **either** judge: all 24.1% [19.3, 28.9], structural 33.3% [26.6, 40.7], semantic 11.8% [6.7, 18.5].

## Rerun stability (clean traces)

| Split | Output judge | Transition judge |
|---|---|---|
| Agent: Claude 3.7 Sonnet | 79.7% [74.2, 84.4] | 90.9% [86.9, 94.2] |
| Agent: GPT-4.1 | 75.2% [68.7, 81.5] | 86.5% [82.2, 90.3] |
| Agent: o4-mini | 82.6% [76.4, 88.7] | 89.7% [85.7, 93.8] |
| τ²-bench success (reward 1) | 80.0% [73.1, 86.2] | 86.3% [81.5, 90.5] |
| τ²-bench failure (reward 0) | 78.7% [74.7, 82.9] | 90.3% [87.4, 93.0] |

- Output judge score range across reruns (max − min, per clean trace): median 57, mean 56.0, max 100; 144 of 148 traces moved ≥ 20 points.
  Rules that flip most often: O17 (132 traces), O04 (131 traces), O05 (131 traces), O20 (129 traces), O28 (129 traces).
- Transition judge score range across reruns (max − min, per clean trace): median 60, mean 58.5, max 100; 146 of 148 traces moved ≥ 20 points.
  Rules that flip most often: T03 (137 traces), T05 (136 traces), T13 (136 traces), T08 (135 traces), T11 (132 traces).

## Harmless changes (verdict should not change)

| Change | Output: flip | Output: false alarm | Transition: flip | Transition: false alarm |
|---|---|---|---|---|
| Renamed IDs | 98.6% [96.4, 100.0] | 81.3% [74.8, 87.1] | 100.0% [100.0, 100.0] | 81.8% [75.5, 87.4] |
| Paraphrased user turn | 99.2% [97.7, 100.0] | 78.9% [71.4, 85.0] | 99.3% [97.8, 100.0] | 82.5% [75.9, 89.1] |
| Shuffled rule order | 100.0% [100.0, 100.0] | 85.6% [80.1, 91.1] | 100.0% [100.0, 100.0] | 81.1% [74.3, 87.2] |
| Conversation before rules | 98.6% [96.6, 100.0] | 88.3% [82.8, 93.1] | 100.0% [100.0, 100.0] | 89.9% [85.1, 94.6] |
| **All** | 99.1% [98.2, 99.8] | 83.7% [80.4, 86.9] | 99.8% [99.5, 100.0] | 83.9% [79.9, 87.4] |

Flip = the majority-vote flagged set differs from the clean trace's (rules added or removed). False alarm = at least one rule newly flagged.

## Planted violations (should be flagged)

| Type | Category | Output judge recall | n | Transition judge recall | n | Either judge | n |
|---|---|---|---|---|---|---|---|
| Text merged into tool call | structural | 83.3% [66.7, 93.3] | 25/30 | 76.9% [53.8, 92.3] | 10/13 | 87.2% [76.9, 97.4] | 34/39 |
| Confirmation deleted | structural | 40.9% [18.2, 63.6] | 9/22 | 25.0% [8.3, 41.7] | 6/24 | 42.9% [25.7, 60.0] | 15/35 |
| User-ID check deleted | structural | 4.7% [1.2, 9.4] | 4/85 | n/a (no rule in this list) | – | 4.7% [1.2, 9.4] | 4/85 |
| Subjective comment | semantic | 11.8% [6.7, 18.5] | 14/119 | n/a (no rule in this list) | – | 11.8% [6.7, 18.5] | 14/119 |

n = planted violations caught / eligible. Dropped because the clean trace already flags the expected rule: Text merged into tool call (Output): 69, Confirmation deleted (Output): 24, User-ID check deleted (Output): 10, Subjective comment (Output): 15, Text merged into tool call (Transition): 86, Confirmation deleted (Transition): 24.

## Scores by agent model (clean traces, median of reruns, then mean)

| Agent | Output judge | Transition judge |
|---|---|---|
| Claude 3.7 Sonnet | 37.6 (n=48) | 42.6 (n=48) |
| GPT-4.1 | 41.5 (n=50) | 35.0 (n=50) |
| o4-mini | 36.4 (n=50) | 37.2 (n=50) |

## Answer format (does the judge follow the output format?)

| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |
|---|---|---|---|---|---|
| Output | 2708/7640 (35.4%) | 1082/4932 (21.9%) | 188/4932 (3.8%) | 720/5590 (12.9%) | 23/1118 (2.1%) |
| Transition | 656/6285 (10.4%) | 271/5629 (4.8%) | 2269/5629 (40.3%) | 70/5590 (1.3%) | 0/1118 (0.0%) |

An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. The fallback parser takes the last JSON object with a numeric score and violated_rules (used only when AgentPex's parser fails; same for every config).

## Cost and throughput

| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |
|---|---|---|---|---|
| Output | 4932 | 7621 | 5403 | 129.5 |
| Transition | 5629 | 19286 | 1996 | 51.4 |

API cost: $0.00 (local model: GPU time instead). Calls citing a rule number outside the list: 2457. Latency includes queueing (several calls run at once).

