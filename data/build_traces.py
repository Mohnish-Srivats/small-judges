"""Convert the 150 selected τ²-bench runs into AgentPex's normalized trace format.

For each run in data/selection.json this does exactly what AgentPex's TauSqImporter._process_trace
does before its LLM augmentation steps:
  1. messages -> TauSqImporter._convert_tau_sq_messages_to_openai_format (AgentPex's own code,
     loaded from the vendored source without importing the rest of AgentPex);
  2. prepend {"role": "system", "content": info.environment_info.policy}.
The plan / init_state / fini_state augmentation (LLM calls) is skipped: our judges don't use it.

Output: data/traces/<trace_id>.json (one per trace) and data/traces/airline_env.json
(policy + AgentPex's AIRLINE_TOOLS). Run: python data/build_traces.py
"""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AGENTPEX = ROOT / "third_party" / "agentpex" / "src" / "traces"


def load_agentpex_converter():
    """Compile AgentPex's converter method from its source file, unmodified, as a plain function."""
    src = (AGENTPEX / "tau_sq_importer.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "TauSqImporter")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == "_convert_tau_sq_messages_to_openai_format")
    header = ast.parse("import json\nfrom typing import Any, Dict, List").body
    ns = {}
    exec(compile(ast.Module(body=header + [fn], type_ignores=[]),
                 str(AGENTPEX / "tau_sq_importer.py"), "exec"), ns)
    method = ns["_convert_tau_sq_messages_to_openai_format"]
    return lambda messages: method(None, messages)  # the method never uses self


def load_airline_tools():
    ns = {}
    exec((AGENTPEX / "tau_sq_airline_tools.py").read_text(), ns)
    return ns["AIRLINE_TOOLS"]


def check_trace(trace_id, messages):
    """Structural checks: tool calls and tool responses pair up one-to-one, names resolved."""
    assert messages[0]["role"] == "system" and messages[0]["content"], trace_id
    call_ids, resp_ids = [], []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                assert tc["type"] == "function" and isinstance(tc["function"]["arguments"], str), (trace_id, i)
                call_ids.append(tc["id"])
        elif m["role"] == "tool":
            assert m["name"] != "unknown", (trace_id, i, "unresolved tool name")
            resp_ids.append(m["tool_call_id"])
    assert sorted(call_ids) == sorted(resp_ids), (trace_id, "tool call / response mismatch")
    assert len(set(call_ids)) == len(call_ids), (trace_id, "duplicate tool call id")
    return len(call_ids)


def main():
    convert = load_agentpex_converter()
    tools = load_airline_tools()
    selection = json.loads((DATA / "selection.json").read_text())
    out_dir = DATA / "traces"
    out_dir.mkdir(exist_ok=True)

    policy = None
    n_written = 0
    for model, entry in selection["models"].items():
        raw_path = DATA / "raw" / entry["source_file"]
        raw_bytes = raw_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == entry["source_sha256"], f"{raw_path} changed"
        raw = json.loads(raw_bytes)

        env = raw["info"]["environment_info"]
        assert policy in (None, env["policy"]), "policies differ between source files"
        policy = env["policy"]  # tool_defs is null in these files; AgentPex uses AIRLINE_TOOLS
        tool_names = {t["function"]["name"] for t in tools}
        used = {tc["name"] for s in raw["simulations"] for m in s["messages"]
                if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
        assert used <= tool_names, f"tools missing from AIRLINE_TOOLS: {used - tool_names}"

        sims = {s["id"]: s for s in raw["simulations"]}
        tasks = {t["id"]: t for t in raw["tasks"]}
        for pick in entry["traces"]:
            sim = sims[pick["sim_id"]]
            messages = [{"role": "system", "content": policy}] + convert(sim["messages"])
            trace_id = f"tau_sq_sim_{sim['id']}"  # same ID scheme as AgentPex's importer
            n_calls = check_trace(trace_id, messages)
            record = {
                "trace_id": trace_id,
                "agent_model": raw["info"]["agent_info"]["llm"],
                "model_key": model,
                "task_id": sim["task_id"],
                "trial": sim["trial"],
                "reward": sim["reward_info"]["reward"],
                "n_messages": len(messages),
                "n_tool_calls": n_calls,
                "messages": messages,
                "tau_sq_reward_info": sim["reward_info"],
                "tau_sq_task": tasks.get(sim["task_id"], {}),
                "source": {"file": entry["source_file"], "sha256": entry["source_sha256"]},
            }
            (out_dir / f"{trace_id}.json").write_text(json.dumps(record, indent=1) + "\n")
            n_written += 1

    (out_dir / "airline_env.json").write_text(json.dumps(
        {"policy": policy, "tools": tools,
         "agentpex_commit": "2ccae0a953d41ffa1f4f816fdcf34b133ab46a04"}, indent=1) + "\n")
    print(f"wrote {n_written} traces to {out_dir}")


if __name__ == "__main__":
    main()
