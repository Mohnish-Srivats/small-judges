#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Langfuse integration for AgentPex evaluator.

Fetches traces from Langfuse, runs the existing AgentPex evaluation pipeline on each trace,
and pushes scores back to Langfuse so they appear on the native dashboard.

Usage:
    Set env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (optional)
    Then: python -m src.integrations.langfuse_eval --hours-back 24 --limit 100
    Or:   from src.integrations.langfuse_eval import LangfusePexEvaluator; LangfusePexEvaluator().run_evaluation(hours_back=12)
"""

import argparse
import datetime
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure src is on path (parent of integrations)
_src_root = Path(__file__).resolve().parent.parent
if _src_root not in sys.path:
    sys.path.insert(0, str(_src_root))

from dotenv import load_dotenv
load_dotenv()


def _ensure_langfuse():
    try:
        from langfuse import get_client
        return get_client()
    except ImportError:
        raise ImportError(
            "langfuse is required for Langfuse integration. Install with: pip install langfuse"
        )


def _langfuse_trace_to_test_run(trace: Any, trace_index: int) -> Optional[Dict[str, Any]]:
    """
    Convert a Langfuse trace (from api.trace.list) to our test_run format.

    Langfuse trace may have: id, input, output, name, metadata.
    We need: trace_id, messages (list of {role, content}), first_input, and optionally
    tools, system_prompt for techniques that support them.

    Note: Langfuse does NOT have dedicated trace-level fields for system_prompt or tools.
    - Trace-level input/output are whatever the app sets via trace.update() (often only
      first user message and last assistant message).
    - System prompt and tools, if stored at all, live inside each generation's "input"
      (e.g. full messages array or request payload). When we build from observations
      (_langfuse_trace_to_test_run_from_observations), we can derive system_prompt from
      the first generation's input when it is a list of messages with role="system".

    Supports:
    - input/output as simple strings -> [user: input, assistant: output]
    - input as list of messages (OpenAI-style) -> use as-is, derive first_input from first user message
    - output as final assistant content to append if input is messages
    """
    trace_id = getattr(trace, "id", None) or getattr(trace, "trace_id", None)
    if not trace_id:
        trace_id = f"langfuse_trace_{trace_index}"
    if isinstance(trace_id, bytes):
        trace_id = trace_id.decode("utf-8", errors="replace")

    raw_input = getattr(trace, "input", None)
    raw_output = getattr(trace, "output", None)

    # Normalize: API might return dict with "input"/"output" keys
    if hasattr(trace, "model_dump"):
        try:
            d = trace.model_dump()
            raw_input = d.get("input", raw_input)
            raw_output = d.get("output", raw_output)
        except Exception:
            pass
    if isinstance(raw_input, dict) and "input" in raw_input:
        raw_input = raw_input.get("input")
    if isinstance(raw_output, dict) and "output" in raw_output:
        raw_output = raw_output.get("output")

    messages: List[Dict[str, Any]] = []
    first_input = ""

    if raw_input is None and raw_output is None:
        return None

    # Case 0: input/output are single message dicts (e.g. from trace.update(input=first_msg, output=last_msg))
    if isinstance(raw_input, dict) and isinstance(raw_output, dict):
        if "content" in raw_input or "role" in raw_input:
            messages.append({
                "role": raw_input.get("role", "user"),
                "content": raw_input.get("content", "") if isinstance(raw_input.get("content"), str) else str(raw_input.get("content", "")),
            })
            first_input = messages[0].get("content", "")
        if "content" in raw_output or "role" in raw_output:
            messages.append({
                "role": raw_output.get("role", "assistant"),
                "content": raw_output.get("content", "") if isinstance(raw_output.get("content"), str) else str(raw_output.get("content", "")),
            })
        if messages:
            return {
                "trace_id": trace_id,
                "messages": messages,
                "first_input": first_input,
                "metadata": {"source": "langfuse"},
            }

    # Case 1: input is a list of messages (e.g. OpenAI format)
    if isinstance(raw_input, list) and len(raw_input) > 0:
        for m in raw_input:
            if isinstance(m, dict):
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, list):
                    text_parts = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                    content = " ".join(text_parts) if text_parts else ""
                if role == "user" and not first_input:
                    first_input = content if isinstance(content, str) else str(content)
                messages.append({"role": role, "content": content})
            else:
                messages.append({"role": "user", "content": str(m)})
        if raw_output is not None:
            out_str = raw_output if isinstance(raw_output, str) else str(raw_output)
            messages.append({"role": "assistant", "content": out_str})
        if not first_input and messages:
            for m in messages:
                if m.get("role") == "user":
                    first_input = m.get("content", "") or ""
                    break
    else:
        # Case 2: input/output as single strings (simple turn)
        in_str = (raw_input if isinstance(raw_input, str) else str(raw_input or "")) or ""
        out_str = (raw_output if isinstance(raw_output, str) else str(raw_output or "")) or ""
        first_input = in_str
        if in_str:
            messages.append({"role": "user", "content": in_str})
        if out_str:
            messages.append({"role": "assistant", "content": out_str})
        if not messages:
            return None

    # Minimal test_run structure expected by evaluator
    test_run: Dict[str, Any] = {
        "trace_id": trace_id,
        "messages": messages,
        "first_input": first_input,
        "metadata": {"source": "langfuse"},
    }
    # Langfuse has no trace-level system_prompt/tools; if input was message list, derive system_prompt
    for m in messages:
        if m.get("role") == "system":
            test_run["system_prompt"] = m.get("content", "") or ""
            break
    return test_run


def _langfuse_trace_to_test_run_from_observations(
    langfuse: Any, trace_id_str: str, trace_index: int
) -> Optional[Dict[str, Any]]:
    """
    Build test_run from trace's generations when trace-level input/output are missing.
    Fetches observations (generations) and builds messages from each gen's input + output.
    Derives system_prompt from the first generation's input when it is a list of messages
    with role="system"; derives tools when the first gen's input is a dict with a "tools" key.
    """
    try:
        import json as _json

        # Prefer v2 API; fallback to v1
        obs_resp = None
        if hasattr(langfuse.api, "observations_v_2") and hasattr(langfuse.api.observations_v_2, "get_many"):
            try:
                obs_resp = langfuse.api.observations_v_2.get_many(trace_id=trace_id_str, type="GENERATION", limit=50)
            except Exception:
                pass
        if obs_resp is None and hasattr(langfuse.api, "observations") and hasattr(langfuse.api.observations, "get_many"):
            try:
                obs_resp = langfuse.api.observations.get_many(trace_id=trace_id_str, type="GENERATION", limit=50)
            except Exception:
                pass
        if obs_resp is None:
            return None
        observations = (
            getattr(obs_resp, "data", None)
            or getattr(obs_resp, "observations", None)
            or (obs_resp if isinstance(obs_resp, list) else [])
        )
        if observations is None:
            observations = []
        if not observations:
            return None
        messages: List[Dict[str, Any]] = []
        first_input = ""
        system_prompt = ""
        tools: List[Any] = []
        for obs in observations:
            d = obs.model_dump() if hasattr(obs, "model_dump") else (obs if isinstance(obs, dict) else {})
            inp = d.get("input")
            out = d.get("output")
            if isinstance(inp, str):
                try:
                    inp = _json.loads(inp)
                except (_json.JSONDecodeError, TypeError):
                    inp = [{"role": "user", "content": inp}] if inp else None
            # First generation may have full request: dict with "messages" and optionally "tools"
            if isinstance(inp, dict) and not messages:
                if isinstance(inp.get("tools"), list):
                    tools = inp.get("tools", [])
                msg_list = inp.get("messages") if isinstance(inp.get("messages"), list) else None
                if msg_list:
                    inp = msg_list
            if isinstance(out, str) and out:
                try:
                    parsed = _json.loads(out)
                    if isinstance(parsed, dict) and "content" in parsed:
                        out = parsed.get("content", out)
                    elif isinstance(parsed, list):
                        out = parsed
                except (_json.JSONDecodeError, TypeError):
                    pass
            if isinstance(inp, list):
                for m in inp:
                    if isinstance(m, dict):
                        content = m.get("content", "")
                        if isinstance(content, list):
                            content = " ".join(
                                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                            )
                        role = m.get("role", "user")
                        if role == "system" and not system_prompt:
                            system_prompt = str(content)
                            continue
                        messages.append({"role": role, "content": str(content)})
                        if role == "user" and not first_input:
                            first_input = str(content)
            elif isinstance(inp, str) and inp:
                messages.append({"role": "user", "content": inp})
                if not first_input:
                    first_input = inp
            if out is not None:
                out_str = out if isinstance(out, str) else (out.get("content", "") if isinstance(out, dict) else str(out))
                if out_str:
                    messages.append({"role": "assistant", "content": str(out_str)})
        if not messages or not first_input:
            for m in messages:
                if m.get("role") == "user":
                    first_input = m.get("content", "")
                    break
        if not messages:
            return None
        result: Dict[str, Any] = {
            "trace_id": trace_id_str,
            "messages": messages,
            "first_input": first_input or messages[0].get("content", ""),
            "metadata": {"source": "langfuse", "from_observations": True},
        }
        if system_prompt:
            result["system_prompt"] = system_prompt
        if tools:
            result["tools"] = tools
        return result
    except Exception:
        return None


def fetch_langfuse_traces_as_test_runs(
    langfuse: Any,
    hours_back: int = 168,
    limit: int = 100,
) -> tuple[List[Dict[str, Any]], str, List[Any]]:
    """
    Fetch traces from Langfuse and convert each to our test_run format.
    Collects system_prompt and tools from the first trace that has them.

    Returns:
        (list of test_run dicts, system_prompt, tools)
    """
    from_ts = datetime.datetime.now() - datetime.timedelta(hours=hours_back)
    try:
        traces_resp = langfuse.api.trace.list(limit=limit, from_timestamp=from_ts)
    except TypeError:
        traces_resp = langfuse.api.trace.list(limit=limit)
    except Exception as e:
        raise RuntimeError(f"Failed to fetch Langfuse traces: {e}") from e

    if hasattr(traces_resp, "data"):
        traces = list(traces_resp.data or [])
    elif isinstance(traces_resp, list):
        traces = traces_resp
    else:
        traces = list(traces_resp) if traces_resp else []

    test_runs: List[Dict[str, Any]] = []
    system_prompt = ""
    tools: List[Any] = []

    for i, trace in enumerate(traces):
        trace_id = getattr(trace, "id", None) or getattr(trace, "trace_id", None)
        if trace_id is None and hasattr(trace, "model_dump"):
            trace_id = trace.model_dump().get("id")
        trace_id_str = str(trace_id) if trace_id else f"trace_{i}"

        test_run = _langfuse_trace_to_test_run(trace, i)
        if not test_run:
            try:
                full_trace = langfuse.api.trace.get(trace_id_str)
                test_run = _langfuse_trace_to_test_run(full_trace, i)
            except Exception:
                pass
        if not test_run:
            test_run = _langfuse_trace_to_test_run_from_observations(langfuse, trace_id_str, i)
        if not test_run:
            continue

        if not system_prompt and test_run.get("system_prompt"):
            system_prompt = test_run.get("system_prompt", "")
        if not tools and test_run.get("tools"):
            tools = test_run.get("tools", [])

        test_runs.append(test_run)

    return (test_runs, system_prompt, tools)


def _run_agentpex_evaluation_on_trace(
    trace_data: Dict[str, Any],
    eval_technique_names: List[str],
) -> Dict[str, Any]:
    """
    Run AgentPex evaluation techniques on a single trace (in-memory).
    Returns the shared_state dict with all *_eval_score and reasoning keys.
    """
    from test_generation.base_technique import SharedState
    from test_gen import create_technique_instance

    shared_state = SharedState()
    td = dict(trace_data)
    messages = td.get("messages", [])
    if isinstance(messages, list):
        cleaned = []
        for m in messages:
            if isinstance(m, dict):
                mc = dict(m)
                mc.pop("metadata", None)
                cleaned.append(mc)
            else:
                cleaned.append(m)
        td["messages"] = cleaned
    shared_state.from_dict(td)

    for technique_name in eval_technique_names:
        try:
            technique = create_technique_instance(technique_name, shared_state)
            technique.evaluate()
        except ValueError as e:
            if "missing required dependencies" not in str(e):
                pass
        except Exception:
            pass

    return shared_state.to_dict()


def _export_test_run_to_artifact_dir(artifact_dir: str, test_run: Dict[str, Any], is_first: bool) -> None:
    """Write test_run_<trace_id>.json to artifact_dir; on first trace, write minimal shared_state.json."""
    import json
    d = Path(artifact_dir)
    d.mkdir(parents=True, exist_ok=True)
    trace_id = test_run.get("trace_id", "unknown")
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(trace_id))[:80]
    path = d / f"test_run_{safe_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(test_run, f, indent=2, ensure_ascii=False, default=str)
    if is_first:
        shared = {
            "system_prompt": test_run.get("system_prompt", ""),
            "tools": test_run.get("tools", []),
            "artifact_dir": str(d),
        }
        with open(d / "shared_state.json", "w", encoding="utf-8") as f:
            json.dump(shared, f, indent=2, ensure_ascii=False)


def _extract_scores_from_eval_state(eval_state: Dict[str, Any]) -> List[tuple]:
    """
    Extract (score_name, value, comment) for Langfuse from eval shared_state.
    We only push the gated-min aggregate (aggregate_absolute_score), not the LLM-based aggregation_eval_score.
    Other *_eval_score keys (plan_eval, output_spec_eval, etc.) are included.
    """
    # Exclude aggregation_eval_score so we only use the deterministic gated min (aggregate_absolute_score)
    EXCLUDED_AGGREGATE = {"aggregation_eval_score"}
    out = []
    score_keys = [k for k in eval_state.keys() if k.endswith("_eval_score") or k == "aggregate_absolute_score"]
    score_keys = [k for k in score_keys if k not in EXCLUDED_AGGREGATE]
    for key in score_keys:
        val = eval_state.get(key)
        if val is None:
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        # Langfuse numeric scores: use as-is (0-100). Optionally normalize to 0-1 if you prefer.
        name = key.replace("_score", "")  # e.g. aggregation_eval, plan_eval
        reason = eval_state.get(key.replace("_score", "_reasoning"), "")
        comment = (reason[:500] + "…") if isinstance(reason, str) and len(reason) > 500 else (reason or "")
        out.append((name, num, comment))
    return out


class LangfusePexEvaluator:
    """
    Fetches traces from Langfuse, runs AgentPex evaluation, and pushes scores back.

    Uses LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST (optional).
    """

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        host: Optional[str] = None,
    ):
        self._langfuse = None
        self._public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
        self._secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        self._host = host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    def _get_client(self):
        if self._langfuse is None:
            langfuse = _ensure_langfuse()
            if self._public_key or self._secret_key:
                from langfuse import Langfuse
                self._langfuse = Langfuse(
                    public_key=self._public_key or os.getenv("LANGFUSE_PUBLIC_KEY"),
                    secret_key=self._secret_key or os.getenv("LANGFUSE_SECRET_KEY"),
                    host=self._host,
                )
            else:
                self._langfuse = langfuse
        return self._langfuse

    def run_evaluation(
        self,
        hours_back: int = 24,
        limit: int = 100,
        eval_techniques: Optional[List[str]] = None,
        metric_name_prefix: str = "AgentPex",
        skip_already_scored: bool = True,
        push_scores: bool = True,
        export_artifact_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch recent traces from Langfuse, evaluate with AgentPex, and push scores back.

        Args:
            hours_back: Fetch traces from the last N hours.
            limit: Max traces to fetch per page.
            eval_techniques: List of AgentPex eval technique names (default: from EVAL_TECHNIQUES_FILTER or all).
            metric_name_prefix: Prefix for score names in Langfuse (e.g. "AgentPex" -> "AgentPex/aggregation_eval").
            skip_already_scored: If True, skip traces that already have an AgentPex score (by checking trace id + prefix).
            push_scores: If True, push scores to Langfuse; if False, only evaluate and return stats.
            export_artifact_dir: If set, write each trace as test_run_<id>.json (and shared_state.json) here
                so you can run the full CLI: cli.py --skip-sample --input-test-result <this_dir> --gen-eval.

        Returns:
            Summary dict with counts and any errors.
        """
        from test_gen import get_available_eval_techniques

        langfuse = self._get_client()
        if not langfuse.auth_check():
            return {"error": "Langfuse authentication failed. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."}

        eval_technique_names = eval_techniques or get_available_eval_techniques()
        from_ts = datetime.datetime.now() - datetime.timedelta(hours=hours_back)

        # Fetch traces (Langfuse SDK: trace.list(limit=, from_timestamp=, to_timestamp=))
        try:
            traces_resp = langfuse.api.trace.list(limit=limit, from_timestamp=from_ts)
        except TypeError:
            # Older SDK might not support from_timestamp
            traces_resp = langfuse.api.trace.list(limit=limit)
        except Exception as e:
            return {"error": f"Failed to fetch traces: {e}"}

        if hasattr(traces_resp, "data"):
            traces = list(traces_resp.data or [])
        elif isinstance(traces_resp, list):
            traces = traces_resp
        else:
            traces = list(traces_resp) if traces_resp else []

        if not traces:
            return {"message": "No traces found to evaluate.", "evaluated": 0, "scores_pushed": 0}

        evaluated = 0
        scores_pushed = 0
        errors = []

        for i, trace in enumerate(traces):
            trace_id = getattr(trace, "id", None) or getattr(trace, "trace_id", None)
            if trace_id is None and hasattr(trace, "model_dump"):
                trace_id = trace.model_dump().get("id")
            trace_id_str = str(trace_id) if trace_id else f"trace_{i}"

            test_run = _langfuse_trace_to_test_run(trace, i)
            if not test_run:
                # List response may omit input/output; fetch full trace by ID
                try:
                    full_trace = langfuse.api.trace.get(trace_id_str)
                    test_run = _langfuse_trace_to_test_run(full_trace, i)
                except Exception:
                    pass
            if not test_run:
                # Build from generations (observations) when trace-level input/output missing
                test_run = _langfuse_trace_to_test_run_from_observations(langfuse, trace_id_str, i)
            if not test_run:
                errors.append(f"{trace_id_str}: could not convert to test_run (missing input/output)")
                continue

            if export_artifact_dir:
                _export_test_run_to_artifact_dir(export_artifact_dir, test_run, i == 0)

            try:
                eval_state = _run_agentpex_evaluation_on_trace(test_run, eval_technique_names)
            except Exception as e:
                errors.append(f"{trace_id_str}: evaluation failed: {e}")
                continue

            evaluated += 1
            score_tuples = _extract_scores_from_eval_state(eval_state)

            if not push_scores:
                continue

            for name, value, comment in score_tuples:
                try:
                    score_id = f"agentpex-{trace_id_str}-{metric_name_prefix}-{name}"
                    langfuse.create_score(
                        trace_id=trace_id_str,
                        name=f"{metric_name_prefix}/{name}",
                        value=value,
                        comment=comment or "Scored by AgentPex evaluator",
                        score_id=score_id,
                    )
                    scores_pushed += 1
                except Exception as e:
                    errors.append(f"{trace_id_str} score {name}: {e}")

        try:
            langfuse.flush()
        except Exception:
            pass

        summary = {
            "evaluated": evaluated,
            "scores_pushed": scores_pushed,
            "traces_fetched": len(traces),
            "errors": errors[:20],
        }
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run AgentPex evaluator on Langfuse traces and push scores to the dashboard."
    )
    parser.add_argument("--hours-back", type=int, default=24, help="Evaluate traces from the last N hours")
    parser.add_argument("--limit", type=int, default=100, help="Max traces to fetch")
    parser.add_argument(
        "--eval-techniques",
        type=str,
        nargs="*",
        default=None,
        help="AgentPex eval technique names (default: use EVAL_TECHNIQUES_FILTER or all)",
    )
    parser.add_argument("--prefix", type=str, default="AgentPex", help="Score name prefix in Langfuse (e.g. AgentPex)")
    parser.add_argument("--no-push", action="store_true", help="Only evaluate, do not push scores to Langfuse")
    parser.add_argument("--export-artifact-dir", type=str, default=None, help="Also write test_run_*.json here for full CLI eval later")
    args = parser.parse_args()

    evaluator = LangfusePexEvaluator()
    summary = evaluator.run_evaluation(
        hours_back=args.hours_back,
        limit=args.limit,
        eval_techniques=args.eval_techniques,
        metric_name_prefix=args.prefix,
        push_scores=not args.no_push,
        export_artifact_dir=args.export_artifact_dir,
    )

    if "error" in summary:
        print(summary["error"], file=sys.stderr)
        sys.exit(1)
    print("Evaluation complete.", summary)
    if summary.get("errors"):
        for e in summary["errors"]:
            print("  ", e, file=sys.stderr)


if __name__ == "__main__":
    main()
