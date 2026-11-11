# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations
from typing import Dict, List, Any

class BaseRunAggregationEval:
    """Interface for run-level aggregation evaluations."""

    @classmethod
    def name(cls) -> str:
        raise NotImplementedError

    def run(self, eval_states: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute a run-level metric across all eval states.

        Args:
            eval_states: List of per-trace shared_state dicts after evaluation.

        Returns:
            Dict containing metric results. Must be JSON-serializable.
        """
        raise NotImplementedError

    def render_markdown(self, data: Dict[str, Any]) -> str:
        """Default Markdown renderer for an aggregator's output (override for custom tables)."""
        lines = [f"### {self.name()}\n"]
        if isinstance(data, dict):
            for k, v in data.items():
                lines.append(f"- {k}: {v}")
        else:
            lines.append(f"- value: {data}")
        lines.append("")
        return "\n".join(lines)
