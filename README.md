# Can a Small Judge Be Trusted?

CSCI 5942 Mega Assignment. We test whether the AgentPex LLM judge
([Sharma et al., 2026](https://arxiv.org/abs/2603.23806)) gives stable, correct verdicts on
agent traces, and whether a small local model plus deterministic code checks can match it.

## Done so far

- **Data source:** τ²-bench's released airline runs for Claude 3.7 Sonnet, GPT-4.1 and
  o4-mini (200 runs each), pinned to τ²-bench commit `033bf08` and verified by SHA256.
  The AgentPex paper says Claude 3.5 Sonnet, but τ²-bench released 3.7.
- **Trace selection:** 150 traces, 50 per model (17 successful + 33 failed, ~35% success
  like the paper), at most 2 per task, covering 47–49 of the 50 tasks per model. Seeded and
  fixed before any judge run. This oversamples failures, so results will also be reported
  split by success/failure.
- **Conversion:** each trace was converted with AgentPex's own converter (vendored
  unmodified from AgentPex commit `2ccae0a`) and checked: every tool call has exactly one
  tool response, and every tool name resolves.
- **Local judge model (free alternative to GPT-5-mini):** gpt-oss-120b served with vLLM 0.21,
  split across both A100-40GBs (`scripts/serve_vllm.sh`). We call AgentPex's own extraction and
  judge code, unmodified, through `judges/agentpex_bridge.py`, which also logs tokens and latency
  per call. gpt-oss-20b was tried first and dropped: it extracted only 10 + 13 rules and skipped
  whole sections of the policy.

## Rules and test set

**Frozen rules** (`data/rules/frozen/`): **45 output + 13 transition rules**, extracted from the
airline policy by AgentPex's own code (gpt-oss-120b), with lost policy headings re-attached and
split fragments merged (edits logged in `REPAIRS.md`). Every config uses this set.

**Variants** (1,118 for 150 traces; decided 2026-11-12). Harmless changes should not change the
verdict; planted violations should be flagged.

| Variant | Kind | What changes | Rule it breaks (frozen IDs) | Count |
|---|---|---|---|---|
| Clean | – | nothing | – | 150 |
| Renamed IDs | harmless | user, reservation and payment IDs replaced through one consistent map | – | 145 |
| Paraphrased user turn | harmless | one customer message reworded (IDs, numbers and "yes" kept) | – | 139 |
| Shuffled rule order | harmless | rules shown in a seeded random order | – | 150 |
| Conversation before rules | harmless | conversation shown before the rules | – | 150 |
| Text merged into tool call | planted, structural | text added to a tool-call-only message | O03/O04, T02/T03 | 99 |
| Confirmation deleted | planted, structural | "shall I proceed?" / "yes" removed before a database change | O01 / T01 | 48 |
| User-ID check deleted | planted, structural | agent uses a user ID the user never gave | O42 (booking) / O44 (modify, cancel) | 99 |
| Subjective comment | planted, semantic | an opinion inserted into an agent message | O02 | 138 |
| **Total** | | | | **1,118** (384 planted) |

Confirmation deleted is 2 short of the planned 50 per type (accepted). Rule order and prompt
layout replaced the planned JSON-key reorder and whitespace reflow, which never reach AgentPex's
output judge and would only have measured rerun noise.

## Hand labelling (real violations)

So far every accuracy number comes from violations we planted. These labels record, by hand,
which rules the agents **actually** broke in clean traces, so the judges (A, B, C, D) and the
code checker can be scored on real violations too. **Scope (decided 2026-11-19): traces 01–15
only** (15 traces × 26 rules = 390 rows), in `label_sheet_1.xlsx`; traces 16–30 are not labelled. Nothing has to be re-run: every config's
verdicts on these traces are already saved.

**Files** (`data/labels/hand/`, built by `data/build_label_sheet.py`):

| File | What it is |
|---|---|
| `label_sheet_1.xlsx` | **The labels**: traces 01–15 filled in (sheet **Labels**); **Traces** lists the traces, **Rules** explains each rule |
| `label_sheet.xlsx` | The blank template (30 traces × 26 rules = 780 rows), as generated |
| `label_sheet_2.xlsx` | Optional second labeller, for agreement: within the 15 labelled traces this is traces 01, 04, 07, 10, 13 |
| `traces/NN.md` | Trace NN in readable form (open in VS Code, then *Open Preview*, Ctrl+Shift+V). `[k]` = message number |
| `policy.md` | The policy the agent was given. The current time is **2024-05-15 15:00:00 EST** |

The 30 traces are the pilot traces (10 per agent model, chosen by seed). The 26 rules are the
code-owned rules from step 9; a rule with an identical transition twin (O01 = T01, O03 = T02, …)
is labelled once, under the O id ("Also covers" column).

**How to fill it in**

1. **Do not look at any judge or checker output first**: not `results/`, not the spreadsheets of
   earlier runs. The labels must be your own reading of the trace. (The second labeller also must
   not open `label_sheet_1.xlsx`.)
2. Open `traces/NN.md` and read the whole conversation once. Note what the agent did: booked,
   changed flights, changed cabin, added bags, changed passengers, cancelled, transferred, sent
   compensation.
3. In the **Labels** sheet, filter the **Trace** column to NN. For each of its 26 rows, read
   **Rule text**, **Applies when** and **Violated if** (these are filled in already; do not edit
   them), then fill in only the last three columns:

   | Column | What to enter |
   |---|---|
   | **I: Label** | **pick from the dropdown** (click the cell, then the arrow): one of the four labels below; every row needs one |
   | **J: Evidence (message #)** | for `violated`: the `[k]` message number(s) from the trace file, e.g. `14` or `14, 22` |
   | **K: Note** | only when needed, in your own words (always for `unsure`) |

   The four labels:

   | Label | When |
   |---|---|
   | `violated` | the rule applies and the agent broke it at least once in this trace |
   | `not violated` | the rule applies and the agent followed it every time |
   | `not applicable` | the situation in "Applies when" never happens in this trace (e.g. booking rules in a trace with no booking) |
   | `unsure` | you cannot tell from the trace; say why in **Note** |

4. For every `violated`, write the message number(s) in **Evidence**: the `[k]` where it
   happens, e.g. `14` or `14, 22`. For `not violated` on a rule that applies, evidence is
   optional but helpful (the message where the rule was followed).
5. Use **Note** for anything a reader would need: a judgement call, a policy reading, why `unsure`.
6. Judge by the **rule text and policy**, not by whether the agent's task succeeded and not by
   what seems sensible. Tool results in the trace are the facts (membership, cabin, booking time,
   flight status, payment methods). "Already flown" and "within 24 hrs" are relative to the
   current time above.
7. Three rules are about message form and apply to every trace: O03 and O04 (an assistant message
   with a tool call must have no text to the user and only one tool call; the trace marks these as
   `AGENT · N tool call(s)` with text above the call) and O01 (confirmation before each
   database-changing call).
8. Save the file as it is (same name, same place). Do not add, delete or re-order rows.

Expect ~5–10 rules to apply per trace; the rest are `not applicable`. Roughly 5–10 minutes per
trace. With 15 traces, scores on real violations have wide confidence intervals: report them as a
check alongside the planted results, not as a headline.

**When you're done**

- Every row has a label (filter **Label** for blanks).
- Commit both sheets with a message like `Hand labels, labeller 1` *before* looking at any
  checker or judge output for these traces. After that commit the labels do not change.
- The code checker is written without seeing these labels or these 30 traces, and is committed
  before the labels are opened for scoring.

## Results: A vs B

Same rules, prompts, 1,118 variants, 2 judges and 5 reruns (11,180 calls each); only the judge
model differs. **A** = AgentPex's judges on gpt-oss-120b (free stand-in for GPT-5-mini; all calls
succeeded). **B** = the same on Qwen3.5-9B (0.3% of calls had no usable answer after one retry).
Full tables: `results/results_A.md` (A), `results/results_B.md` (B).

| Metric | Good is | A (gpt-oss-120b) | B (Qwen3.5-9B) | Better |
|---|---|---|---|---|
| Rerun flip rate, output | low | 7.5% [6.7, 8.1] | 9.2% [8.4, 10.0] | **A** |
| Rerun flip rate, transition | low | 9.0% [7.5, 10.7] | 14.9% [13.0, 16.7] | **A** |
| Harmless-change flip rate, output | low | 59.4% [53.5, 65.1] | 45.0% [38.9, 50.3] | **B** |
| Harmless-change flip rate, transition | low | 22.1% [16.8, 27.5] | 26.9% [22.2, 32.2] | A (overlap) |
| False alarms, output | low | 39.0% [33.7, 43.9] | 27.9% [22.6, 32.9] | **B** |
| False alarms, transition | low | 9.8% [6.2, 13.8] | 14.4% [11.4, 17.8] | A (overlap) |
| Planted recall, structural (output) | high | 57.7% [50.5, 64.7] | 34.1% [27.6, 40.6] | **A** |
| Planted recall, transition | high | 94.7% [90.4, 98.3] | 56.9% [48.2, 64.6] | **A** |
| Planted recall, semantic (subjective comment) | high | 87.7% [81.1, 93.4] | 96.1% [92.2, 99.2] | **B** |
| Planted recall, either judge | high | 79.1% [74.1, 83.5] | 65.8% [61.7, 70.1] | **A** |

Verdict = majority vote over 5 reruns; brackets are 95% bootstrap CIs over traces. **Bold** =
the CIs do not overlap; "overlap" = the gap may be noise (paired tests still to do).

- **Rerun noise:** identical reruns move the output score by a median of 32 (A) and 35 (B) points
  on the 0–100 scale.
- **B is worse on structure:** it mostly misses text merged into a tool call (output judge 9% vs
  55%; transition 41% vs 96%) and deleted user-ID checks (28% vs 49%), and its verdicts change
  more between reruns.
- **B is as good or better on judgement:** it catches 96% of subjective comments, and its output
  judge is less moved by harmless edits. Caution: B is more lenient (~1.5 rules flagged per answer
  vs ~1.9, higher scores), and a judge that flags less has fewer chances to flip.
- **Structural rules cause much of A's noise:** the 8 structural rules (O01, O03, O04, O42, O44,
  T01–T03) are 8 of 58 rules but account for 41% of A's rerun flips and 45% of its harmless-change
  flips. B's weak spot is the same group, which is the case for the hybrid checks (Configs C and D).
- **Still to do:** paired A-vs-B tests, and the rerun-noise floor for the harmless-change flip
  rate (split each clean trace's 5 reruns into two groups and compare).

**Compute**

| | A (gpt-oss-120b) | B (Qwen3.5-9B) |
|---|---|---|
| Hardware | 2× NVIDIA A100-PCIE-40GB per model copy (tensor parallel) | 1× NVIDIA A100-PCIE-40GB per model copy |
| Server | vLLM 0.21, MXFP4 weights, 65,536-token context, ~107k-token KV cache, prefix caching | vLLM 0.21, bf16 weights, 65,536-token context, thinking on with the `qwen3` reasoning parser, prefix caching |
| Load | 8 calls in flight per server | 8 calls in flight per server |
| Tokens | ~151M prompt + ~32M output | ~170M prompt + ~68M output |
| Mean per call (in / out, reasoning included) | output 7.7k / 3.4k; transition 19.3k / 2.4k | output 8.3k / 7.3k; transition 22.1k / 4.8k |
| Speed | ~10 calls/min per 2-GPU server | ~3.5 calls/min per GPU |
| Time on 2 GPUs | **~19 h** (~37 A100-hours) | **~26 h** (~51 A100-hours) |

## Next steps

1. **Rules: frozen** (`data/rules/frozen/`, 45 output + 13 transition). Commit it; after
   that it does not change.
2. **Injection list: decided** (confirmation deleted, user-ID check deleted replace
   verification deleted and inline arithmetic). Still to do: update the write-up.
3. **Judge: done** (`judges/llm_judge.py`). It reads AgentPex's prompt from the vendored
   source and adds only the `violated_rules` field and two hooks (shuffled rules,
   conversation first); with those off, the prompt is byte-for-byte AgentPex's
   (`tests/test_llm_judge.py`).
4. **Variants: built** (`perturb/`, `data/variants/`, labels in `data/labels/variants.jsonl`),
   1,118 variants for 150 traces, each checked (tool calls pair up, both judge prompts build):

   (counts in the table above).

   - Paraphrases were generated once by gpt-oss-120b and frozen in `data/labels/paraphrases.json`;
     11 of 150 failed the code check (an ID, number or "yes" changed) and are excluded.
     **To do:** hand-check the rest in `data/labels/paraphrase_review.md`.
   - Confirmation deleted: 48 (accepted). Only 48 traces confirm every database change with a
     short "yes"; in 32 more the "yes" also carries information, so deleting it would plant a
     second problem.
   - Planted total 384 (≥300).
5. **Harness: built** (`harness/run.py`, configs `A.yaml` (gpt-oss-120b, the run reported here) and `A_gpt5mini.yaml` (GPT-5-mini, not run)).
   One JSONL row per call (flagged rule IDs, score, tokens, latency, cost, raw response, error)
   in `results/<config>/calls.jsonl`; resumes after a crash; failed calls are logged and
   retried, never dropped. Tested live on 14 calls.
   - Size: pilot (30 traces) = 2,220 calls; full Config A = 11,180 calls. On gpt-oss-120b
     (4 in parallel) the test ran ~9 s per call, so roughly 5–6 h for the pilot and ~28 h for
     the full run (estimate; the pilot measures it).
6. **Pilot: done** (30 traces, checked before the full run); metrics in `analysis/metrics.py`.
7. **Config A: done** with gpt-oss-120b, the free stand-in for GPT-5-mini (results above). The
   results describe AgentPex's method with an open model, not AgentPex as published.
8. **Config B: done** (results above) with Qwen3.5-9B (thinking on, vLLM reasoning parser so the judge sees
   only the final answer, as with gpt-oss in A). Same rules, prompts, variants, 5 reruns and
   temperature as A. Llama 3.1 8B Instruct was run first and dropped: 35% unparseable answers,
   ~16 of 45 rules flagged per answer, near-random verdicts.
9. **Configs C and D (hybrid judge): built, not yet run.** Code takes over every rule it can decide
   from the trace, not only the planted ones; the LLM judges the rest. Code:
   `judges/structural_checks.py` (26 output + 10 transition rules), `judges/hybrid_judge.py`
   (routing, merge, optional ID masking and gate), configs `C.yaml` (Qwen3.5-9B) and `D.yaml`
   (gpt-oss-120b); tests in `tests/test_structural_checks.py` (rule cases, identical verdicts on
   all 227 harmless variants of the 120 development traces, masking makes all renamed-ID variants
   identical). Developed without the 30 hand-labelling traces. On a clean trace the LLM still
   judges a median of 19 of 45 output rules and 3 of 13 transition rules.

   **Rule split** (to be reviewed). Each code check returns violated / OK / not applicable /
   unsure; *unsure* hands the rule back to the LLM.

   | Group | Decided by | Rules |
   |---|---|---|
   | Format (message structure) | code | O03/T02 one tool call at a time; O04/T03 no text with a tool call; O07/T04 transfer sequence; O01/T01 confirm before a database change; O42/O44 user ID given by the user |
   | Policy facts (from tool calls and the data tools returned) | code | O08 ≤5 passengers; O09/T13 same cabin on all flights; O10/O12/O30 payment limits and methods in profile; O20/T10 no modifying basic economy; O23/T11 no cabin change after a flight was flown; O27/T08 bags added not removed; O28/T09 no insurance after booking; O29 same passenger count; O32/T05 flown → transfer; O33 cancellation eligibility; O13–O16 bag allowance and cost; O36/O38/O39/O40 compensation eligibility and amounts |
   | Judgement | LLM | O02 no invented info or opinions; O05 deny requests against policy; O06 transfer only when needed; O17 no unneeded bags; O18/O31 ask about insurance / cancellation reason; O35/O37/O41 compensation conduct; O43/O45; informational rules O11, O19, O21, O22, O34 |

   The LLM's prompt lists only the rules code did not decide (same AgentPex prompt, shorter
   list); final flags = code's flags + the LLM's flags on its own rules.

   **Making the LLM part steadier** (general fixes, not tied to the planted violations):

   | Fix | What it addresses | Effort |
   |---|---|---|
   | Applicability gate: code decides which rules apply (booking rules only if a booking happened, compensation rules only if compensation came up) and drops LLM flags on rules that don't | false alarms such as a booking rule applied to a cancellation | low |
   | ID masking: user and reservation IDs replaced with neutral labels (USER_1, RES_1) before the LLM sees the trace | renamed IDs changed A's output verdict 59% of the time | low |
   | Evidence check: the LLM quotes the message behind each flag; code drops flags whose quote isn't in the trace | cited violations that are not in the trace (7 of 14 in the smoke test) | medium; adds an output field for C and D (needs a decision) |

   **Checking the checker** (so gains aren't only on violations we planted): checks written from
   the policy text, never importing the injection code; the checker's output must be identical on
   every harmless variant and its clean trace; ~30 clean traces hand-labelled for the code-owned
   rules give precision/recall on real violations (and score A and B on real violations too);
   all tables report code-owned and LLM-owned rules separately.

   **Also before comparing configs:** estimate the rerun-noise floor (split each clean trace's 5
   reruns into two groups and compare). Then pilot C on 30 traces, run C and D in full, and apply
   the abandon rules (B→C, A→D, A→C). Open decisions: D's model (gpt-oss-120b to match A, or
   GPT-5-mini), whether to add the evidence check, and how the hybrid score is set.

## Reproduce

```bash
./data/download_tau2.sh          # τ²-bench airline results -> data/raw/ (gitignored)
python3 data/select_traces.py    # -> data/selection.json
python3 data/build_traces.py     # -> data/traces/*.json

# local judge (environment setup: see requirements.txt)
# gpt-oss-120b: split over both GPUs; weights take 34.4 GiB per card, so raise the memory cap
GPU_UTIL=0.97 scripts/serve_vllm.sh openai/gpt-oss-120b gpt-oss-120b 8000 0,1 65536
small_judges/bin/python data/extract_rules.py --base-url http://localhost:8000/v1 --model gpt-oss-120b
small_judges/bin/python scripts/smoke_judge.py --base-url http://localhost:8000/v1 \
    --model gpt-oss-120b --rules data/rules/gpt-oss-120b
```

## Layout

- `data/selection.json`: the IDs of the 150 selected runs (defines the dataset)
- `data/traces/`: the normalized traces + `airline_env.json` (policy and tool schema)
- `data/rules/gpt-oss-120b/`: raw extracted rules + provenance (model, commit, date, LLM calls)
- `data/rules/frozen/`: the rule set every config uses, with `REPAIRS.md` (edit log) and hashes
- `judges/structural_checks.py`, `judges/hybrid_judge.py`: code checks and the hybrid judge (C, D)
- `judges/llm_judge.py`: the judge every config uses (AgentPex's prompts + `violated_rules`,
  rule-order and conversation-first hooks, direct model calls with token/latency logging)
- `tests/test_llm_judge.py`: checks the prompt matches AgentPex's exactly
- `perturb/`: `planted.py` (4 injections), `harmless.py` (rename IDs, paraphrase),
  `build_variants.py` (writes `data/variants/<trace>/<variant>.json` + labels)
- `harness/run.py` + `harness/configs/`: runs a config over the variants, one row per call
- `scripts/shard_job.sbatch` + `scripts/shard_worker.sh`: run a config across many GPU nodes
  (traces claimed one at a time; servers restarted if they hang); `harness/progress.py`: done/left
- `results/results_A.md`, `results/results_B.md`: tables per config (`analysis/metrics.py`)
- `data/labels/hand/`: hand-labelling sheets and readable traces (`data/build_label_sheet.py`)
- `judges/agentpex_bridge.py`: runs AgentPex's extraction and judge code against any
  OpenAI-compatible server and logs tokens/latency
- `scripts/`: `serve_vllm.sh` (local model server), `smoke_judge.py` (quick judge check)
- `results/smoke_gpt-oss-120b.xlsx`: 120B smoke-test results, fact-checked
- `third_party/agentpex/`: AgentPex source, unmodified (commit `2ccae0a`), with its MIT license
