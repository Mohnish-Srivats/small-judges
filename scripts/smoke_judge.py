"""Smoke test: run AgentPex's output and transition judges on a few traces, a few times each,
and print score, tokens and latency per call. Not an experiment; results go to the scratch path
given by --out (default: print only).

python scripts/smoke_judge.py --base-url http://localhost:8000/v1 --model gpt-oss-20b \
    --rules data/rules/gpt-oss-20b --n-per-model 1 --reruns 2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judges import agentpex_bridge as bridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--rules", required=True, help="folder with output_rules.json, transition_rules.json")
    ap.add_argument("--n-per-model", type=int, default=1)
    ap.add_argument("--reruns", type=int, default=2)
    ap.add_argument("--out", help="optional JSONL path for raw results")
    args = ap.parse_args()
    bridge.configure(args.base_url, args.model, 1.0)

    rules_dir = Path(args.rules)
    rules = {"output_spec": [r["text"] for r in json.loads((rules_dir / "output_rules.json").read_text())],
             "transition_spec": [r["text"] for r in json.loads((rules_dir / "transition_rules.json").read_text())]}

    selection = json.loads((ROOT / "data" / "selection.json").read_text())
    trace_ids = [f"tau_sq_sim_{t['sim_id']}" for m in selection["models"].values()
                 for t in m["traces"][: args.n_per_model]]

    out = open(args.out, "w") if args.out else None
    print(f"{'trace':14s} {'judge':16s} run  score  prompt_tok  out_tok  reason_tok  latency_s")
    for tid in trace_ids:
        trace = json.loads((ROOT / "data" / "traces" / f"{tid}.json").read_text())
        for judge in ("output_spec", "transition_spec"):
            for run in range(args.reruns):
                score, reasoning, call = bridge.run_judge(judge, trace["messages"], rules[judge])
                c = call or {}
                print(f"{tid[11:25]:14s} {judge:16s} {run:3d}  {str(score):5s}  {str(c.get('prompt_tokens')):10s}  "
                      f"{str(c.get('completion_tokens')):7s}  {str(c.get('reasoning_tokens')):10s}  {c.get('latency_s')}")
                if score is None:
                    print("   FAILED:", (reasoning or "")[:300])
                if out:
                    out.write(json.dumps({"trace_id": tid, "model_key": trace["model_key"], "judge": judge,
                                          "run": run, "score": score, "reasoning": reasoning, "call": call}) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
