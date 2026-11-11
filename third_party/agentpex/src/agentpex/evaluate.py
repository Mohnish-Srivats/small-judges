# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Run AgentPex evaluation on a list of traces (test_run dicts).

Returns evaluation state plus a "scores" list with names prefixed by score_name_prefix
(e.g. AgentPex/plan_eval) so the caller can push to Langfuse or use elsewhere.
"""

from typing import Any, Dict, List, Optional


def evaluate(
    traces: List[Dict[str, Any]],
    eval_techniques: Optional[List[str]] = None,
    *,
    score_name_prefix: str = "AgentPex",
) -> List[Dict[str, Any]]:
    """
    Run AgentPex evaluation on each trace.

    Args:
        traces: List of test_run dicts (each with trace_id, messages, first_input, etc.).
        eval_techniques: Optional list of technique names (e.g. plan_eval, aggregation_eval).
            If None, uses get_available_eval_techniques().
        score_name_prefix: Prefix for score names in the returned "scores" list
            (e.g. "AgentPex" -> "AgentPex/plan_eval"). Default "AgentPex".

    Returns:
        List of evaluation result dicts (one per trace). Each dict includes:
        - All raw keys (plan_eval_score, plan_eval_reasoning, etc.).
        - "scores": list of {"name": "<prefix>/<eval_name>", "value": <float>, "comment": "<str>"}
          so the caller can push to Langfuse or other backends. Names use the gated-min
          aggregate only (aggregate_absolute), not the LLM-based aggregation_eval.
    """
    from test_gen import get_available_eval_techniques
    from integrations.langfuse_eval import (
        _run_agentpex_evaluation_on_trace,
        _extract_scores_from_eval_state,
    )

    names = eval_techniques or get_available_eval_techniques()
    results = []
    for trace_data in traces:
        try:
            state = _run_agentpex_evaluation_on_trace(trace_data, names)
            # Add prefixed score list for export (e.g. to Langfuse)
            score_tuples = _extract_scores_from_eval_state(state)
            state["scores"] = [
                {
                    "name": f"{score_name_prefix}/{name}",
                    "value": value,
                    "comment": comment or "",
                }
                for name, value, comment in score_tuples
            ]
            results.append(state)
        except Exception:
            out = dict(trace_data) if isinstance(trace_data, dict) else {}
            out["scores"] = []
            results.append(out)
    return results
