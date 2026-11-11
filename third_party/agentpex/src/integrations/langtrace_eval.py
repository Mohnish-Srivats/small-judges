#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Langtrace integration for AgentPex evaluator.

Fetches traces from Langtrace via its REST API, runs the existing AgentPex evaluation
pipeline on each trace, and pushes scores back so they appear on the Langtrace dashboard.

Usage:
    Set env: LANGTRACE_API_KEY, LANGTRACE_PROJECT_ID, LANGTRACE_API_HOST (optional)
    Then: python -m src.integrations.langtrace_eval --limit 100
    Or:   from src.integrations.langtrace_eval import LangtracePexEvaluator; LangtracePexEvaluator().run_evaluation(limit=50)
"""

import argparse
import json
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

try:
    import requests
except ImportError:
    raise ImportError("requests is required. Install with: pip install requests")


def _parse_otel_attributes(raw_attrs: Any) -> Dict[str, Any]:
    """Parse OTEL-style attributes (JSON string or dict) into a flat dict."""
    if isinstance(raw_attrs, str):
        try:
            raw_attrs = json.loads(raw_attrs)
        except (json.JSONDecodeError, TypeError):
            return {}
    if isinstance(raw_attrs, dict):
        out = {}
        for k, v in raw_attrs.items():
            if isinstance(v, dict):
                out[k] = v.get("stringValue", v.get("intValue", v.get("doubleValue", str(v))))
            else:
                out[k] = v
        return out
    return {}


def _parse_otel_events(raw_events: Any) -> List[Dict[str, Any]]:
    """Parse OTEL events from a JSON string or list."""
    if isinstance(raw_events, str):
        try:
            raw_events = json.loads(raw_events)
        except (json.JSONDecodeError, TypeError):
            return []
    if isinstance(raw_events, list):
        return raw_events
    return []


def _extract_messages_from_span(span: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Extract conversation messages from a Langtrace OTEL span.

    Langtrace stores prompts/completions in events with names like
    'gen_ai.content.prompt' and 'gen_ai.content.completion'. The event
    attributes contain the serialized message list.

    Falls back to span-level attributes like 'llm.request.messages' /
    'llm.response.choices' if events are missing.
    """
    messages: List[Dict[str, str]] = []

    # Top-level messages / message (some API responses)
    raw_msgs = span.get("messages") or span.get("message")
    if raw_msgs is not None:
        if isinstance(raw_msgs, list):
            for m in raw_msgs:
                if isinstance(m, dict):
                    messages.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
        elif isinstance(raw_msgs, dict):
            messages.append({"role": raw_msgs.get("role", "user"), "content": str(raw_msgs.get("content", ""))})
        if messages:
            return messages

    # Langtrace POST /traces returns spans with "events" and "attributes" as JSON strings (see docs)
    events = _parse_otel_events(span.get("events", "[]"))
    for event in events:
        event_name = event.get("name", "")
        event_attrs = event.get("attributes", {})
        if isinstance(event_attrs, str):
            try:
                event_attrs = json.loads(event_attrs)
            except (json.JSONDecodeError, TypeError):
                event_attrs = {}

        raw = None
        if event_name == "gen_ai.content.prompt":
            raw = event_attrs.get("gen_ai.prompt")
        elif event_name == "gen_ai.content.completion":
            raw = event_attrs.get("gen_ai.completion")
        # Some providers use langfuse-style or OTEL attribute names
        if raw is None and event_name == "gen_ai.content.prompt":
            raw = event_attrs.get("input") or event_attrs.get("input.value")
        if raw is None and event_name == "gen_ai.content.completion":
            raw = event_attrs.get("output") or event_attrs.get("output.value")

        if raw is None:
            continue
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                messages.append({"role": "user" if "prompt" in event_name else "assistant", "content": raw})
                continue
        if isinstance(raw, list):
            for m in raw:
                if isinstance(m, dict):
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                        content = " ".join(text_parts) if text_parts else ""
                    messages.append({"role": role, "content": str(content)})

    if messages:
        return messages

    # Fallback: span-level input/output (e.g. from some API responses)
    span_input = span.get("input")
    span_output = span.get("output")
    if span_input is not None or span_output is not None:
        if isinstance(span_input, list):
            for m in span_input:
                if isinstance(m, dict):
                    messages.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
        elif isinstance(span_input, str) and span_input:
            messages.append({"role": "user", "content": span_input})
        if isinstance(span_output, list):
            for m in span_output:
                if isinstance(m, dict):
                    messages.append({"role": m.get("role", "assistant"), "content": str(m.get("content", ""))})
        elif isinstance(span_output, str) and span_output:
            messages.append({"role": "assistant", "content": span_output})
        if messages:
            return messages

    attrs = _parse_otel_attributes(span.get("attributes", "{}"))
    # Try prompt/completion in attributes (e.g. gen_ai.prompt, gen_ai.completion)
    prompt_attr = attrs.get("gen_ai.prompt") or attrs.get("llm.prompt") or attrs.get("prompt")
    completion_attr = attrs.get("gen_ai.completion") or attrs.get("llm.completion") or attrs.get("completion")
    if prompt_attr or completion_attr:
        if isinstance(prompt_attr, str) and prompt_attr:
            try:
                parsed_prompt = json.loads(prompt_attr)
                if isinstance(parsed_prompt, list):
                    for m in parsed_prompt:
                        if isinstance(m, dict):
                            messages.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
                else:
                    messages.append({"role": "user", "content": prompt_attr})
            except (json.JSONDecodeError, TypeError):
                messages.append({"role": "user", "content": prompt_attr})
        elif isinstance(prompt_attr, list):
            for m in prompt_attr if all(isinstance(x, dict) for x in prompt_attr) else []:
                messages.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})
        if isinstance(completion_attr, str) and completion_attr:
            try:
                parsed = json.loads(completion_attr)
                if isinstance(parsed, list):
                    for m in parsed:
                        if isinstance(m, dict):
                            messages.append({"role": m.get("role", "assistant"), "content": str(m.get("content", ""))})
                else:
                    messages.append({"role": "assistant", "content": completion_attr})
            except (json.JSONDecodeError, TypeError):
                messages.append({"role": "assistant", "content": completion_attr})
        elif isinstance(completion_attr, dict) and completion_attr.get("content") is not None:
            messages.append({"role": "assistant", "content": str(completion_attr.get("content", ""))})
        elif isinstance(completion_attr, list):
            for m in completion_attr if all(isinstance(x, dict) for x in completion_attr) else []:
                messages.append({"role": m.get("role", "assistant"), "content": str(m.get("content", ""))})
        if messages:
            return messages

    req_messages_raw = attrs.get("llm.request.messages") or attrs.get("gen_ai.request.messages")
    resp_choices_raw = attrs.get("llm.response.choices") or attrs.get("gen_ai.response.choices")

    if req_messages_raw:
        if isinstance(req_messages_raw, str):
            try:
                req_messages_raw = json.loads(req_messages_raw)
            except (json.JSONDecodeError, TypeError):
                req_messages_raw = None
        if isinstance(req_messages_raw, list):
            for m in req_messages_raw:
                if isinstance(m, dict):
                    messages.append({"role": m.get("role", "user"), "content": str(m.get("content", ""))})

    if resp_choices_raw:
        if isinstance(resp_choices_raw, str):
            try:
                resp_choices_raw = json.loads(resp_choices_raw)
            except (json.JSONDecodeError, TypeError):
                resp_choices_raw = None
        if isinstance(resp_choices_raw, list):
            for c in resp_choices_raw:
                if isinstance(c, dict):
                    messages.append({"role": c.get("role", "assistant"), "content": str(c.get("content", c.get("message", {}).get("content", "")))})

    return messages


def _langtrace_span_to_test_run(span: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """
    Convert a Langtrace OTEL span to AgentPex test_run format.

    A Langtrace trace result is a list of spans (one per LLM call).
    Each span contains events with prompt/completion data.
    """
    trace_id = span.get("trace_id") or span.get("traceId") or f"langtrace_trace_{index}"
    if isinstance(trace_id, bytes):
        trace_id = trace_id.decode("utf-8", errors="replace")
    trace_id = str(trace_id)

    messages = _extract_messages_from_span(span)
    if not messages:
        return None

    first_input = ""
    for m in messages:
        if m.get("role") == "user":
            first_input = m.get("content", "")
            break
    if not first_input and messages:
        first_input = messages[0].get("content", "")

    attrs = _parse_otel_attributes(span.get("attributes", "{}"))

    return {
        "trace_id": trace_id,
        "messages": messages,
        "first_input": first_input,
        "metadata": {
            "source": "langtrace",
            "span_id": span.get("span_id") or span.get("spanId"),
            "model": attrs.get("gen_ai.request.model") or attrs.get("llm.request.model"),
            "span_name": span.get("name"),
        },
    }


def _run_agentpex_evaluation_on_trace(
    trace_data: Dict[str, Any],
    eval_technique_names: List[str],
) -> Dict[str, Any]:
    """Run AgentPex evaluation techniques on a single trace (in-memory)."""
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
    """Write test_run_<trace_id>.json to artifact_dir."""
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
    """Extract (score_name, value, comment) from AgentPex eval shared_state. Only gated-min aggregate (aggregate_absolute_score), not aggregation_eval_score."""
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
        name = key.replace("_score", "")
        reason = eval_state.get(key.replace("_score", "_reasoning"), "")
        comment = (reason[:500] + "…") if isinstance(reason, str) and len(reason) > 500 else (reason or "")
        out.append((name, num, comment))
    return out


class LangtracePexEvaluator:
    """
    Fetches traces from Langtrace, runs AgentPex evaluation, and pushes scores back.

    Uses LANGTRACE_API_KEY, LANGTRACE_PROJECT_ID, LANGTRACE_API_HOST.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        project_id: Optional[str] = None,
        api_host: Optional[str] = None,
    ):
        self._api_key = api_key or os.getenv("LANGTRACE_API_KEY")
        self._project_id = project_id or os.getenv("LANGTRACE_PROJECT_ID")
        self._api_host = (api_host or os.getenv("LANGTRACE_API_HOST", "https://app.langtrace.ai")).rstrip("/")

    def _fetch_traces(self, page: int = 1, page_size: int = 50) -> Dict[str, Any]:
        """Fetch a page of traces from the Langtrace REST API."""
        url = f"{self._api_host}/api/traces"
        headers = {
            "x-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "page": page,
            "pageSize": min(page_size, 100),
            "projectId": self._project_id,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _push_score(self, trace_id: str, span_id: str, score_name: str, score_value: float, comment: str = "") -> bool:
        """
        Push a score back to Langtrace. Docs: userScore (e.g. 1-5 or 0-1), userId, spanId, traceId.
        Try SDK evaluate(data=...) then positional evaluate(spanId, traceId, userScore, userId).
        """
        try:
            from langtrace_python_sdk import SendUserFeedback
            # Langtrace docs: numeric rating (e.g. 1-5). We send 0-1 (score_value/100) or 1-5 scale
            user_score = max(0.0, min(1.0, score_value / 100.0))
            user_id = f"agentpex-evaluator-{score_name}"
            data = {
                "traceId": trace_id,
                "spanId": span_id or "",
                "userScore": user_score,
                "userId": user_id,
            }
            SendUserFeedback().evaluate(data=data)
            return True
        except ImportError:
            pass
        except TypeError:
            # Some SDK versions use class method: evaluate(spanId, traceId, userScore, userId)
            try:
                from langtrace_python_sdk import SendUserFeedback
                SendUserFeedback.evaluate(
                    span_id or "",
                    trace_id,
                    max(0.0, min(1.0, score_value / 100.0)),
                    f"agentpex-evaluator-{score_name}",
                )
                return True
            except Exception:
                pass
        except Exception:
            pass

        try:
            url = f"{self._api_host}/api/trace"
            headers = {
                "x-api-key": self._api_key,
                "Content-Type": "application/json",
                "User-Agent": "opentelemetry-python",
            }
            payload = {
                "resourceSpans": [{
                    "resource": {
                        "attributes": {
                            "service.name": {"stringValue": "agentpex-evaluator"},
                        }
                    },
                    "scopeSpans": [{
                        "spans": [{
                            "traceId": trace_id,
                            "spanId": f"agentpex-{score_name[:8]}",
                            "name": f"AgentPex/{score_name}",
                            "kind": 1,
                            "startTimeUnixNano": str(int(__import__("time").time() * 1e9)),
                            "endTimeUnixNano": str(int(__import__("time").time() * 1e9)),
                            "attributes": {
                                "agentpex.score.name": {"stringValue": score_name},
                                "agentpex.score.value": {"doubleValue": score_value},
                                "agentpex.score.comment": {"stringValue": comment[:500] if comment else ""},
                            },
                        }]
                    }]
                }]
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=10)
            return resp.status_code == 200
        except Exception:
            return False

    def run_evaluation(
        self,
        limit: int = 100,
        page: int = 1,
        eval_techniques: Optional[List[str]] = None,
        metric_name_prefix: str = "AgentPex",
        push_scores: bool = True,
        export_artifact_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch traces from Langtrace, evaluate with AgentPex, and optionally push scores back.

        Args:
            limit: Max traces to fetch (pages through results automatically).
            page: Starting page number.
            eval_techniques: List of AgentPex eval technique names (default: all available).
            metric_name_prefix: Prefix for score names.
            push_scores: If True, push scores to Langtrace.
            export_artifact_dir: If set, write test_run_*.json files here.

        Returns:
            Summary dict with counts and any errors.
        """
        if not self._api_key:
            return {"error": "LANGTRACE_API_KEY is required. Set it as an environment variable or pass to constructor."}
        if not self._project_id:
            return {"error": "LANGTRACE_PROJECT_ID is required. Set it as an environment variable or pass to constructor."}

        from test_gen import get_available_eval_techniques
        eval_technique_names = eval_techniques or get_available_eval_techniques()

        all_spans: List[Dict[str, Any]] = []
        current_page = page
        page_size = min(limit, 100)

        while len(all_spans) < limit:
            try:
                data = self._fetch_traces(page=current_page, page_size=page_size)
            except Exception as e:
                if not all_spans:
                    return {"error": f"Failed to fetch traces: {e}"}
                break

            traces_data = data.get("traces", data)
            result = traces_data.get("result", [])
            metadata = traces_data.get("metadata", {})

            # API: traces.result is list of lists; each inner list = spans for one trace (see Langtrace POST /traces docs)
            for trace_group in result:
                if isinstance(trace_group, list):
                    all_spans.extend(trace_group)
                elif isinstance(trace_group, dict):
                    # Trace-level object may have nested spans
                    nested = trace_group.get("spans") or trace_group.get("children") or trace_group.get("data")
                    if isinstance(nested, list) and nested:
                        for sp in nested:
                            if isinstance(sp, dict):
                                sp = dict(sp)
                                sp.setdefault("trace_id", trace_group.get("trace_id") or trace_group.get("traceId"))
                                sp.setdefault("traceId", trace_group.get("traceId") or trace_group.get("trace_id"))
                                all_spans.append(sp)
                            else:
                                all_spans.append(sp)
                    else:
                        all_spans.append(trace_group)

            total_pages = metadata.get("total_pages", 1)
            if current_page >= total_pages:
                break
            current_page += 1

        all_spans = all_spans[:limit]

        if not all_spans:
            return {"message": "No traces found to evaluate.", "evaluated": 0, "scores_pushed": 0}

        evaluated = 0
        scores_pushed = 0
        errors = []

        for i, span in enumerate(all_spans):
            test_run = _langtrace_span_to_test_run(span, i)
            if not test_run:
                trace_id = span.get("trace_id") or span.get("traceId") or f"span_{i}"
                errors.append(f"{trace_id}: could not extract messages from span")
                continue

            if export_artifact_dir:
                _export_test_run_to_artifact_dir(export_artifact_dir, test_run, i == 0)

            try:
                eval_state = _run_agentpex_evaluation_on_trace(test_run, eval_technique_names)
            except Exception as e:
                errors.append(f"{test_run['trace_id']}: evaluation failed: {e}")
                continue

            evaluated += 1
            score_tuples = _extract_scores_from_eval_state(eval_state)

            if not push_scores:
                continue

            span_id = span.get("span_id") or span.get("spanId") or ""
            for name, value, comment in score_tuples:
                full_name = f"{metric_name_prefix}/{name}"
                try:
                    ok = self._push_score(
                        trace_id=test_run["trace_id"],
                        span_id=str(span_id),
                        score_name=full_name,
                        score_value=value,
                        comment=comment,
                    )
                    if ok:
                        scores_pushed += 1
                except Exception as e:
                    errors.append(f"{test_run['trace_id']} score {name}: {e}")

        return {
            "evaluated": evaluated,
            "scores_pushed": scores_pushed,
            "traces_fetched": len(all_spans),
            "errors": errors[:20],
        }


def main():
    parser = argparse.ArgumentParser(
        description="Run AgentPex evaluator on Langtrace traces and push scores back."
    )
    parser.add_argument("--limit", type=int, default=100, help="Max traces to fetch")
    parser.add_argument("--page", type=int, default=1, help="Starting page number")
    parser.add_argument(
        "--eval-techniques",
        type=str,
        nargs="*",
        default=None,
        help="AgentPex eval technique names (default: all)",
    )
    parser.add_argument("--prefix", type=str, default="AgentPex", help="Score name prefix")
    parser.add_argument("--no-push", action="store_true", help="Only evaluate, do not push scores")
    parser.add_argument("--export-artifact-dir", type=str, default=None, help="Write test_run_*.json here for CLI eval later")
    args = parser.parse_args()

    evaluator = LangtracePexEvaluator()
    summary = evaluator.run_evaluation(
        limit=args.limit,
        page=args.page,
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
