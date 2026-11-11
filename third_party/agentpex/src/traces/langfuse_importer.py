# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Langfuse Trace Importer - fetches traces from Langfuse API and converts to our format.
Input: optional JSON config {"hours_back": 168, "limit": 50}
Env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
"""
import json
import os
import time
from typing import Any, Dict, List
from .base_importer import BaseImporter
from test_generation.base_technique import SharedState

def _get_langfuse_client():
    from langfuse import Langfuse
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSE_SECRET_KEY")
    if not pk or not sk:
        raise ValueError("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY.")
    return Langfuse(public_key=pk, secret_key=sk, host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))

class LangfuseImporter(BaseImporter):
    def _load_input_data(self):
        hours_back, limit = 168, 50
        if self.input_file.exists():
            try:
                with open(self.input_file) as f:
                    cfg = json.load(f)
                hours_back, limit = cfg.get("hours_back", hours_back), cfg.get("limit", limit)
            except Exception:
                pass
        lf = _get_langfuse_client()
        if not lf.auth_check():
            raise RuntimeError("Langfuse auth failed.")
        from integrations.langfuse_eval import fetch_langfuse_traces_as_test_runs
        test_runs, system_prompt, tools = fetch_langfuse_traces_as_test_runs(lf, hours_back=hours_back, limit=limit)
        if not test_runs:
            raise ValueError("No Langfuse traces converted.")
        print(f"Fetched {len(test_runs)} traces from Langfuse")
        return {"traces": test_runs, "system_prompt": system_prompt or "", "tools": tools or []}

    def _extract_system_prompt_and_tools(self):
        return (self.input_data.get("system_prompt", "") or "", self.input_data.get("tools", []) or [])

    def _get_traces(self):
        return self.input_data.get("traces", [])

    def _process_trace(self, trace_data, index, shared_state):
        messages = trace_data.get("messages", [])
        first_input = trace_data.get("first_input", "") or self._extract_first_input(messages)
        trace_id = trace_data.get("trace_id", f"langfuse_trace_{index}")
        aug = self._augment_test_with_techniques({"first_input": first_input, "technique": "langfuse_imported", "messages": messages}, shared_state)
        return {"trace_id": trace_id, "timestamp": time.time(), "provider": "langfuse", "model": "imported", "temperature": 0.0,
            "metadata": {"imported_from": "langfuse", "trace_index": index, **dict(trace_data.get("metadata") or {})}, "used_failure_tool": False, "used_completion_tool": False,
            "first_action_failure": False, "messages": messages, "first_input": first_input,
            "init_state": aug.get("init_state", ""), "fini_state": aug.get("fini_state", ""), "plan": aug.get("plan", ""),
            **{k: shared_state.get(k, []) for k in shared_state.keys()}}
