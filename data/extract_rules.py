"""Extract the airline output and transition rules once with AgentPex's own extraction code.

Writes data/rules/<tag>/{output_rules.json, transition_rules.json, provenance.json} and keeps
AgentPex's per-attempt files in data/rules/<tag>/agentpex_artifacts/. Rules get stable IDs
(O01.., T01..) in extraction order; these IDs are what every experiment reports.

Local vLLM:  python data/extract_rules.py --base-url http://localhost:8000/v1 --model gpt-oss-20b
OpenAI API:  python data/extract_rules.py --model gpt-5-mini-2025-08-07 --openai
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judges import agentpex_bridge as bridge  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--openai", action="store_true", help="use OPENAI_API_KEY from env/.env")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tag", help="output folder name (default: model name)")
    args = ap.parse_args()

    out_dir = ROOT / "data" / "rules" / (args.tag or args.model)
    if out_dir.exists() and any(out_dir.glob("*_rules.json")):
        sys.exit(f"{out_dir} already has rules; rules are frozen once extracted. Use a new --tag.")
    (out_dir / "agentpex_artifacts").mkdir(parents=True, exist_ok=True)

    api_key = None
    if args.openai:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        api_key = os.environ["OPENAI_API_KEY"]
    bridge.configure(args.base_url, args.model, args.temperature, api_key=api_key)

    env = json.loads((ROOT / "data" / "traces" / "airline_env.json").read_text())
    t0 = time.time()
    output_rules, transition_rules = bridge.extract_rules(env["policy"], env["tools"],
                                                          out_dir / "agentpex_artifacts")

    for prefix, name, rules in (("O", "output", output_rules), ("T", "transition", transition_rules)):
        records = [{"id": f"{prefix}{i:02d}", "text": r} for i, r in enumerate(rules, 1)]
        (out_dir / f"{name}_rules.json").write_text(json.dumps(records, indent=1) + "\n")
    (out_dir / "provenance.json").write_text(json.dumps({
        "model": args.model, "base_url": args.base_url, "temperature": args.temperature,
        "agentpex_commit": env["agentpex_commit"], "date": time.strftime("%Y-%m-%d %H:%M"),
        "n_output_rules": len(output_rules), "n_transition_rules": len(transition_rules),
        "paper_counts": {"output": 68, "transition": 36},
        "wall_s": round(time.time() - t0, 1), "llm_calls": bridge.CALL_LOG,
    }, indent=1) + "\n")
    print(f"{len(output_rules)} output rules, {len(transition_rules)} transition rules "
          f"({len(bridge.CALL_LOG)} LLM calls, {time.time() - t0:.0f}s) -> {out_dir}")


if __name__ == "__main__":
    main()
