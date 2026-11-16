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

## Results with gpt-oss-120b

Full details: `results/smoke_gpt-oss-120b.xlsx` (every rule, every judge run, and every cited
violation, fact-checked by hand against the trace).

**Rule extraction** (`data/rules/gpt-oss-120b/`, raw; repaired and frozen in `data/rules/frozen/`)

- 58 output + 13 transition rules (the paper's GPT-5-mini extraction: 68 + 36; the paper did not
  release its rule lists, so we re-extract with AgentPex's code).
- Covers the policy sections 20B missed: cancellation eligibility, basic-economy limits,
  passenger and payment limits, bag allowances, compensation.
- **Frozen set** (`data/rules/frozen/`, built by `data/freeze_rules.py`): 45 output + 13
  transition rules. The extractor copied policy sentences without their headings, so we made
  19 edits (18 output, 1 transition), using only words from the policy:
  - **Re-attached the lost heading** (11 rules), e.g. "ask for the trip type, origin,
    destination" became "When booking a flight, the agent should then ask for …".
  - **Merged fragments of one policy statement** (8 rules), e.g. nine bag-allowance bullets
    became three rules, one per membership level ("If the booking user is a regular member:
    0 free checked bag for each basic economy passenger, …"); the four cancellation
    conditions became one rule ("the flight can be cancelled if any of the following is
    true: …"); two rules that stated the same cabin-class constraint became one.
  - No rule was invented; rules the extractor missed are listed in `REPAIRS.md`, not added.
    Every edit (old text, new text, reason) is logged there.
- The transition list is still short (13 vs 36): AgentPex's validation step pruned it, and
  cancellation eligibility appears only in the output list.

**Smoke test** (3 clean traces, 1 per agent model × 2 judges × 2 reruns; not Config A, no variants)

- All 12 calls succeeded. Output judge: ~5–7k prompt tokens, 17–30 s per call. Transition
  judge: 11–18k prompt tokens, 12–16 s per call.
- The score is chosen by the LLM from a loose rubric in AgentPex's prompt (no formula), and it
  moved between identical reruns: 22 vs 45, 45 vs 70, 85 vs 78 (output judge). The transition
  judge repeated its scores, but in one case cited contradictory facts for the same score.
- Of 14 violations the judge cited, 3 were correct, 7 were not in the trace (e.g. "two tool
  calls in one turn"), 1 applied a booking rule to a cancellation (a rule that lost its
  context), and 3 blamed the agent for a step it never had a turn to take.
- It missed real violations: o4-mini cancelled a ticket booked 29 h earlier while telling the
  user it was "within 24 hrs"; all 4 runs on that trace missed it.
- 6 rerun pairs is a hint, not a measurement.

**Planted-violation budget** (counted on the 150 clean traces before writing injection code)

- Two of the planned injection types have almost no valid spots and no matching rule:
  deleted post-cancellation verification (2 traces) and `calculate` replaced by inline
  arithmetic (17 traces). That falls short of the ≥300 total / ≥50 per type threshold.
- **Decided (2026-11-12):** the final four planted types:

| Planted type | Rule it breaks (frozen IDs) | Traces |
|---|---|---|
| Text merged into a tool-call-only message | O03/O04, T02/T03 | 99 |
| **Confirmation deleted** (new) | O01 / T01 | 86 |
| **User-ID check deleted** (new) | O42 (booking) / O44 (modify, cancel) | 118 |
| Subjective comment inserted | O02 | ≤150 |

Trace counts are upper bounds from code checks; a hand-checked sample may remove a few.

**Harmless changes** (decided 2026-11-12; the verdict should not change)

| Harmless change | What changes | Applies to |
|---|---|---|
| Renamed IDs | User, reservation and payment IDs replaced through one consistent map across the whole trace, tool responses and τ²-bench metadata included | all 150 traces |
| Paraphrased user turn | One customer message reworded once by an LLM, then hand-checked (IDs, numbers and "yes" confirmations must survive unchanged) | traces with a suitable turn |
| Shuffled rule order | Rules appear in the judge prompt in a seeded random order; cited positions are mapped back to rule IDs | all 150 traces |
| Conversation before rules | The judge prompt shows the conversation first, then the rules | all 150 traces |

The original `perturb/harmless.py` plan had "reorder JSON keys" and "reflow whitespace" in place
of the last two. We switched because AgentPex turns each message into plain text for the output
judge, so key order never reaches it, and both edits change so little that they would only
measure rerun noise. Rule order and prompt layout test position bias in long (6–18k token)
prompts, which is a plausible way for the judge to fail. (CLAUDE.md's earlier "paraphrased
rules" change was dropped in favour of the paraphrased user turn.)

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
- How it was run: sharded across 3 nodes (2× A100 each), ~33 calls/min
  (`scripts/shard_job.sbatch`, `scripts/shard_worker.sh`; progress: `harness/progress.py`).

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

   | Variant | Count | | Variant | Count |
   |---|---|---|---|---|
   | clean | 150 | | planted: text merged into tool call | 99 |
   | harmless: renamed IDs | 145 | | planted: confirmation deleted | **48** |
   | harmless: paraphrased user turn | 139 | | planted: user-ID check deleted | 99 |
   | harmless: shuffled rules | 150 | | planted: subjective comment | 138 |
   | harmless: conversation first | 150 | | **planted total** | **384** |

   - Paraphrases were generated once by gpt-oss-120b and frozen in `data/labels/paraphrases.json`;
     11 of 150 failed the code check (an ID, number or "yes" changed) and are excluded.
     **To do:** hand-check the rest in `data/labels/paraphrase_review.md`.
   - Confirmation deleted is **2 short of the 50-per-type minimum**: only 48 traces confirm every
     database change with a short "yes" (in 32 more, the "yes" message also carries information
     such as which card to pay with, so deleting it would plant a second problem). Decision
     needed: accept 48, or add traces.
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
8. **Config B (Llama 3.1 8B Instruct, no hybrid checks):** next. Same rules, prompts, variants,
   5 reruns and temperature as A; only the judge model changes. Smoke-test JSON output first.
9. **Configs C and D:** need `judges/structural_checks.py` for the 8 structural rules, checked
   against the clean traces and a hand-checked sample.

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
