# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Langfuse platform: convert client-fetched trace objects into AgentPex test_run format.

Does not fetch from the API; the client is responsible for fetching traces (e.g. via
langfuse.api.trace.list() or trace.get()). See README for expected trace format.
"""

from typing import Any, Dict, List, Optional, Tuple


def _ensure_trace_obj(t: Any) -> Any:
    """If t is a dict, wrap so getattr(t, 'id', None) etc. work."""
    if t is None or not isinstance(t, dict):
        return t
    d = t

    class _Wrap:
        @property
        def id(self):
            return d.get("id") or d.get("trace_id")

        @property
        def trace_id(self):
            return d.get("trace_id") or d.get("id")

        @property
        def input(self):
            return d.get("input")

        @property
        def output(self):
            return d.get("output")

        def model_dump(self):
            return d

    return _Wrap()


def import_traces(
    traces: List[Any],
    *,
    langfuse_client: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], str, List[Any]]:
    """
    Convert Langfuse trace objects (already fetched by the client) into AgentPex test_run format.

    Does not call the Langfuse API. The client must fetch traces (e.g. with
    langfuse.api.trace.list() or trace.get()) and pass them here.

    Args:
        traces: List of trace objects. Each can be a Langfuse SDK trace (with .id, .input, .output
            or .model_dump()), or a dict with keys id (or trace_id), input, output. See README
            for the expected format.
        langfuse_client: Optional Langfuse client. When provided and a trace has no trace-level
            input/output, we use it to fetch the full trace and/or observations (generations)
            so that system_prompt and tools can be derived.

    Returns:
        (list of test_run dicts, system_prompt, tools)
        - test_run dicts have trace_id, messages, first_input, and optionally system_prompt, tools.
        - system_prompt and tools are taken from the first trace that has them.
    """
    from integrations.langfuse_eval import (
        _langfuse_trace_to_test_run,
        _langfuse_trace_to_test_run_from_observations,
    )

    test_runs: List[Dict[str, Any]] = []
    system_prompt = ""
    tools: List[Any] = []

    for i, raw_trace in enumerate(traces):
        trace = _ensure_trace_obj(raw_trace)
        trace_id = getattr(trace, "id", None) or getattr(trace, "trace_id", None)
        if trace_id is None and hasattr(trace, "model_dump"):
            try:
                trace_id = trace.model_dump().get("id") or trace.model_dump().get("trace_id")
            except Exception:
                pass
        trace_id_str = str(trace_id) if trace_id else f"langfuse_trace_{i}"

        test_run = _langfuse_trace_to_test_run(trace, i)
        if not test_run and langfuse_client:
            try:
                full_trace = langfuse_client.api.trace.get(trace_id_str)
                test_run = _langfuse_trace_to_test_run(full_trace, i)
            except Exception:
                pass
        if not test_run and langfuse_client:
            test_run = _langfuse_trace_to_test_run_from_observations(langfuse_client, trace_id_str, i)
        if not test_run:
            continue

        if not system_prompt and test_run.get("system_prompt"):
            system_prompt = test_run.get("system_prompt", "")
        if not tools and test_run.get("tools"):
            tools = test_run.get("tools", [])

        test_runs.append(test_run)

    return (test_runs, system_prompt, tools)
