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

## Config A results (gpt-oss-120b, done 2026-11-15)

AgentPex's output and transition judges, unchanged except for the `violated_rules` field, run on
all 1,118 variants × 2 judges × 5 reruns = 11,180 calls (all succeeded; 0 cited rule numbers out
of range). Judge model: gpt-oss-120b in place of GPT-5-mini (free; see step 7 below). Full tables:
`results/results.md`.

| Metric | Output judge | Transition judge | Good is |
|---|---|---|---|
| Rerun flip rate (clean, per trace × rule) | 7.5% [6.7, 8.1] | 9.0% [7.5, 10.7] | low |
| Clean traces with ≥1 rule that flips across reruns | 94.7% [90.7, 98.0] | 66.0% [58.7, 74.0] | low |
| Perturbation flip rate (all harmless) | 59.4% [53.5, 65.1] | 22.1% [16.8, 27.5] | low |
| False alarms (all harmless) | 39.0% [33.7, 43.9] | 9.8% [6.2, 13.8] | low |
| Planted recall (all types) | 68.8% [63.6, 74.1] | 94.7% [90.4, 98.3] | high |
| Planted recall, structural | 57.7% [50.5, 64.7] | 94.7% [90.4, 98.3] | high |
| Planted recall, semantic | 87.7% [81.1, 93.4] | – | high |

Verdict = majority vote over 5 reruns; brackets are 95% bootstrap CIs over traces.

- **Rerun noise:** identical reruns move the output score by a median of 32 points (0–100 scale).
- **Harmless changes:** the output judge's flagged rules change on 59% of harmless variants, about
  equally for all four changes; the transition judge is much steadier (22%).
- **Missed violations:** the output judge catches only 55% of text merged into a tool call and 48.5%
  of deleted user-ID checks; the transition judge catches ~95% of structural plants.
- **Structural rules cause much of the noise:** the 8 structural rules (O01, O03, O04, O42, O44, T01–T03)
  are 8 of 58 rules but account for 41% of rerun flips and 45% of harmless-change flips; O03 and O04
  are the two most-flipping rules. This is the case for the hybrid checks (Configs C and D).
- **Still to do:** estimate the rerun-noise floor for the perturbation flip rate (split each trace's 5
  clean reruns into two groups and compare), so harmless changes aren't blamed for plain noise.

**Compute**

| | |
|---|---|
| Hardware | 2× NVIDIA A100-PCIE-40GB (model split across both, tensor parallel) |
| Server | vLLM 0.21, gpt-oss-120b (MXFP4), 65,536-token context, 97% GPU memory, ~107k-token KV cache, prefix caching (~80% hit rate) |
| Load | 8 calls in flight per 2-GPU server |
| Tokens | ~151M prompt + ~32M output (mean per call: output judge 7.7k in / 3.4k out; transition judge 19.3k in / 2.4k out, reasoning included) |
| Speed | ~10 calls/min per 2-GPU server; mean latency 52 s (output judge), 40 s (transition judge) |
| Time on 2 GPUs | **~19 h** (11,180 calls ÷ ~10/min), i.e. ~37 A100-hours |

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
5. **Harness: built** (`harness/run.py`, configs `A.yaml` for GPT-5-mini and `A_oss120b.yaml`).
   One JSONL row per call (flagged rule IDs, score, tokens, latency, cost, raw response, error)
   in `results/<config>/calls.jsonl`; resumes after a crash; failed calls are logged and
   retried, never dropped. Tested live on 14 calls.
   - Size: pilot (30 traces) = 2,220 calls; full Config A = 11,180 calls. On gpt-oss-120b
     (4 in parallel) the test ran ~9 s per call, so roughly 5–6 h for the pilot and ~28 h for
     the full run (estimate; the pilot measures it).
6. **Pilot: done** (30 traces, checked before the full run); metrics in `analysis/metrics.py`.
7. **Config A: done** with gpt-oss-120b, the free stand-in for GPT-5-mini (results above). The
   results describe AgentPex's method with an open model, not AgentPex as published.
8. **Config B: running** with Qwen3.5-9B (thinking on, vLLM reasoning parser so the judge sees
   only the final answer, as with gpt-oss in A). Same rules, prompts, variants, 5 reruns and
   temperature as A. Llama 3.1 8B Instruct was run first and dropped: 35% unparseable answers,
   ~16 of 45 rules flagged per answer, near-random verdicts (kept in `results/B_llama/`).
9. **Configs C and D (hybrid judge): planned.** Code takes over every rule it can decide from the
   trace, not only the planted ones; the LLM judges the rest.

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
- `judges/llm_judge.py`: the judge every config uses (AgentPex's prompts + `violated_rules`,
  rule-order and conversation-first hooks, direct model calls with token/latency logging)
- `tests/test_llm_judge.py`: checks the prompt matches AgentPex's exactly
- `perturb/`: `planted.py` (4 injections), `harmless.py` (rename IDs, paraphrase),
  `build_variants.py` (writes `data/variants/<trace>/<variant>.json` + labels)
- `harness/run.py` + `harness/configs/`: runs a config over the variants, one row per call
- `scripts/shard_job.sbatch` + `scripts/shard_worker.sh`: run a config across many GPU nodes
  (traces claimed one at a time; servers restarted if they hang); `harness/progress.py`: done/left
- `results/results.md`: Config A tables (`analysis/metrics.py`)
- `judges/agentpex_bridge.py`: runs AgentPex's extraction and judge code against any
  OpenAI-compatible server and logs tokens/latency
- `scripts/`: `serve_vllm.sh` (local model server), `smoke_judge.py` (quick judge check)
- `results/smoke_gpt-oss-120b.xlsx`: 120B smoke-test results, fact-checked
- `third_party/agentpex/`: AgentPex source, unmodified (commit `2ccae0a`), with its MIT license
