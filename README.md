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

## Reproduce

```bash
./data/download_tau2.sh          # τ²-bench airline results -> data/raw/ (gitignored)
python3 data/select_traces.py    # -> data/selection.json
python3 data/build_traces.py     # -> data/traces/*.json
```

## Layout

- `data/selection.json`: the IDs of the 150 selected runs (defines the dataset)
- `data/traces/`: the normalized traces + `airline_env.json` (policy and tool schema)
- `third_party/agentpex/`: the two AgentPex files we use, unmodified, with their MIT license
