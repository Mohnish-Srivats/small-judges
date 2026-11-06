# Open concerns

Sources: instructor feedback on the concept doc (**[I]**) and our own review (**[O]**).

## 1. Domain scope [I][O]
The traces cover airline, retail and telecom, but we only described sorting the rules for airline.
- **Proposed:** downselect to airline only.
- **To check:** how many airline traces are available. Do they still give us ≥300 planted violations, with ≥50 of each type?

## 2. Planted-violation bias [I]
We design the planted violations ourselves, so they may lean toward ones that are easy to check structurally. If so, the hybrid judge looks good just because it catches what we built it to catch.
- **Proposed:** also report recall on naturally occurring violations, using AgentPex's 15 human-labeled traces and/or a small set we label ourselves (`data/labels/`).

## 3. Temperature [I][O]
Baseline A runs GPT-5-mini at temp 1.0, as in the paper. Next to that, a "flip rate" result can look like a strawman.
- **Proposed:** add config **A_t0** (GPT-5-mini at temp 0). It's a cheap extra row.
- **Also decide:** the Llama temperature for B/C. At temp 0 locally, the rerun flip rate is ~0% almost automatically. Report it, but don't count it as a win.

## 4. Token estimate: 2 calls vs. ~9 calls [I]
The compute table uses 2 LLM calls per trace (output + transition rules), but we also cite ~9 calls / ~77k tokens per trace for AgentPex.
- **To fix:** either justify using only the 2 rule-check calls (we skip rule extraction etc.) or redo the estimate with all calls.

## 5. Dollar cost of the GPT-5-mini side [I]
Add a $ figure for configs A and D (2 configs × ~117M tokens), plus A_t0. This is the cost we're arguing against.
- **To do:** recompute with current GPT-5-mini pricing (the slides say ~$51/config, which we need to verify).

## 6. Stop rule "C beats A" is a high bar [O]
An 8B model beating GPT-5-mini by ≥5 pts of recall is unlikely.
- **Consider:** a non-inferiority framing: "C is within X pts of A at Y× lower cost."

## 7. Decode throughput assumption [O]
[800] tok/s decode for Llama 8B on an RTX 8000 needs batching. Single-stream decode is ~40 tok/s.
- **To do:** measure prefill and decode tok/s ourselves (`bench/throughput.py`) and replace the bracketed estimates.

## 8. C's token budget is an upper bound [O]
C sends only semantic rules to Llama, so it uses fewer tokens than B. Report C's actual tokens; that's part of the cost result.

## 9. AgentPex's LLM cache will fake a 0% rerun flip rate [O]
`agentpex/src/llm_cache.py` caches responses keyed on (model, temperature, messages). If it's on, reruns 2–5 replay run 1.
- **To do:** set `LLM_CACHE_DISABLE=1` for every judge run.
