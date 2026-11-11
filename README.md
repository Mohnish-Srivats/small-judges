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

**Rule extraction** (`data/rules/gpt-oss-120b/`, not frozen yet)

- 58 output + 13 transition rules (the paper's GPT-5-mini extraction: 68 + 36; the paper did not
  release its rule lists, so we re-extract with AgentPex's code).
- Covers the policy sections 20B missed: cancellation eligibility, basic-economy limits,
  passenger and payment limits, bag allowances, compensation.
- 43 of 71 rules are fine; 21 lost their context because the extractor copies policy sentences
  word for word without their headings (e.g. "0 free checked bags for basic economy" without
  "for regular members"; the 4 cancellation conditions without "cancel only if"); 7 are
  duplicates.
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
- Candidate replacements that do break an extracted rule: delete the confirmation step before
  a database change (86 traces, O01/T01) and delete the user-ID check (118 traces, O56/O57).
  With the two kept types (text merged into a tool-call message: 99; subjective comment: ≤150)
  that gives up to ~450, every type ≥50. Not decided yet.

## Next steps

1. **Freeze the rules.** Repair the 120B rules that lost their context (re-attach the policy
   heading, merge the bag-allowance and cancellation-condition fragments, drop exact
   duplicates), log every edit, and freeze them for all configs.
2. **Decide the injection list.** Replace the two unworkable injection types (proposed:
   confirmation deleted, user-ID check deleted) and update the write-up.
3. **Build the judge harness** (`judges/llm_judge.py`): numbered rules, the `violated_rules`
   field, per-run logging; Configs A–D all go through it.
4. **Build the variants:** 4 meaning-preserving perturbations and the planted violations, one
   function per type, then hand-check a sample.
5. **Pilot:** 30 traces × 5 reruns, whole pipeline, before the full run.
6. **Config A judge model:** GPT-5-mini (as in the paper, needs an API key) or gpt-oss-120b as
   the free stand-in. If gpt-oss-120b, the results describe AgentPex's method with an open model,
   not AgentPex as published.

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
- `data/rules/gpt-oss-120b/`: extracted rules + provenance (model, commit, date, LLM calls)
- `judges/agentpex_bridge.py`: runs AgentPex's extraction and judge code against any
  OpenAI-compatible server and logs tokens/latency
- `scripts/`: `serve_vllm.sh` (local model server), `smoke_judge.py` (quick judge check)
- `results/smoke_gpt-oss-120b.xlsx`: 120B smoke-test results, fact-checked
- `third_party/agentpex/`: AgentPex source, unmodified (commit `2ccae0a`), with its MIT license
