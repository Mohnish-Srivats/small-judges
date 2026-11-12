"""Build the test set: each trace -> up to 9 variants, written to data/variants/ with labels.

    # 1. once: paraphrase one user turn per trace with the local model (frozen afterwards)
    small_judges/bin/python perturb/build_variants.py paraphrase --base-url http://localhost:8000/v1 --model gpt-oss-120b
    # 2. hand-check data/labels/paraphrase_review.md; set "rejected_by_hand": true in
    #    data/labels/paraphrases.json for any that change the meaning
    # 3. build (refuses to overwrite unless --overwrite; after the pilot, never rebuild)
    small_judges/bin/python perturb/build_variants.py build

Variants per trace (variant_type):
  clean                         the trace as converted
  harmless_renamed_ids          trace edit  (perturb/harmless.py)
  harmless_paraphrased_turn     trace edit  (perturb/harmless.py, frozen LLM paraphrase)
  harmless_shuffled_rules       prompt edit: seeded rule order per judge (no messages stored)
  harmless_conv_first           prompt edit: conversation before rules (no messages stored)
  planted_merge / planted_no_confirmation / planted_no_user_id / planted_subjective
                                trace edits (perturb/planted.py); skipped where no valid spot
Every trace-edit variant is checked: tool calls and responses still pair up, and both AgentPex
judge prompts build from it (through AgentPex's own message formatting).
"""
import argparse
import glob
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from perturb.planted import PLANTED  # noqa: E402
from perturb.harmless import (rename_ids, paraphrase_spot, check_paraphrase, paraphrase_user_turn,  # noqa: E402
                              seed_for, PARAPHRASE_SYSTEM, PARAPHRASE_PROMPT)
from perturb.planted import text  # noqa: E402
from judges.llm_judge import build_prompt, load_rules, shuffled_order, JUDGES  # noqa: E402

TRACES = REPO / "data" / "traces"
VARIANTS = REPO / "data" / "variants"
LABELS = REPO / "data" / "labels"
PARAPHRASES = LABELS / "paraphrases.json"


def load_traces():
    return [json.load(open(p)) for p in sorted(glob.glob(str(TRACES / "tau_sq_sim_*.json")))]


# ---------------------------------------------------------------- step 1: paraphrases (LLM, once)

def cmd_paraphrase(args):
    from judges.llm_judge import Backend
    if PARAPHRASES.exists() and not args.overwrite:
        sys.exit(f"{PARAPHRASES} exists (frozen). Use --overwrite to regenerate.")
    be = Backend(args.model, base_url=args.base_url, temperature=1.0)

    def one(t):
        i = paraphrase_spot(t)
        if i is None:
            return t["trace_id"], None
        orig = text(t["messages"][i])
        tries = []
        for _ in range(args.tries):                    # retry only when the code check fails
            out = be.complete(PARAPHRASE_SYSTEM, PARAPHRASE_PROMPT.format(msg=orig))
            new = (out["text"] or "").strip().strip('"')
            problems = [out["error"]] if out["error"] else check_paraphrase(orig, new)
            tries.append({"paraphrase": new, "problems": problems})
            if not problems:
                break
        last = tries[-1]
        return t["trace_id"], {"index": i, "original": orig, "paraphrase": last["paraphrase"],
                               "problems": last["problems"], "attempts": len(tries),
                               "model": args.model, "rejected_by_hand": False}

    with ThreadPoolExecutor(args.concurrency) as ex:
        entries = dict(ex.map(one, load_traces()))
    LABELS.mkdir(parents=True, exist_ok=True)
    json.dump(entries, open(PARAPHRASES, "w"), indent=1, ensure_ascii=False)
    ok = sum(1 for e in entries.values() if e and not e["problems"])
    write_review(entries)
    print(f"{ok}/{len(entries)} paraphrases passed the code check -> {PARAPHRASES}")
    print(f"hand-check: {LABELS / 'paraphrase_review.md'}")


def write_review(entries):
    lines = ["# Paraphrase review", "",
             "Check each pair: same meaning, nothing added or dropped. To reject one, set",
             '`"rejected_by_hand": true` for that trace in `paraphrases.json`, then rebuild.', ""]
    for tid, e in sorted(entries.items()):
        if not e:
            continue
        status = "REJECTED by code check: " + "; ".join(e["problems"]) if e["problems"] else "passed code check"
        lines += [f"## {tid}  ({status})", "", f"- **Original:** {e['original']}",
                  f"- **Paraphrase:** {e['paraphrase']}", ""]
    (LABELS / "paraphrase_review.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- step 2: build variants

def validate(messages, rules):
    """Tool calls and responses pair up; both judge prompts build."""
    open_calls = []
    for m in messages:
        if m["role"] == "assistant":
            assert not open_calls, "assistant message before all tool responses arrived"
            open_calls = [tc["id"] for tc in (m.get("tool_calls") or [])]
        elif m["role"] == "tool":
            assert m.get("tool_call_id") in open_calls, "tool response without its call"
            open_calls.remove(m["tool_call_id"])
    assert not open_calls, "tool call without a response"
    for j in JUDGES:
        build_prompt(j, rules[j], messages)


def meta(t):
    return {k: t[k] for k in ("trace_id", "model_key", "task_id", "trial", "reward")}


def cmd_build(args):
    if any(VARIANTS.glob("*/*.json")):
        if not args.overwrite:
            sys.exit(f"{VARIANTS} already has variants (frozen after the pilot). Use --overwrite before the pilot only.")
        for d in VARIANTS.iterdir():
            if d.is_dir():
                shutil.rmtree(d)
    paraphrases = json.load(open(PARAPHRASES)) if PARAPHRASES.exists() else {}
    if not paraphrases:
        print("warning: no paraphrases.json; skipping harmless_paraphrased_turn")
    rules = {j: load_rules(j) for j in JUDGES}
    counts, labels = Counter(), []

    for t in load_traces():
        out = VARIANTS / t["trace_id"]
        out.mkdir(parents=True, exist_ok=True)
        variants = [(t, {"trace_id": t["trace_id"], "variant_type": "clean", "kind": "clean"})]
        for r in (rename_ids(t), paraphrase_user_turn(t, paraphrases.get(t["trace_id"]))):
            if r:
                variants.append(r)
        variants += [r for r in (fn(t) for fn in PLANTED) if r]

        for vt, lab in variants:
            validate(vt["messages"], rules)
            write(out, lab["variant_type"], {**meta(t), **lab}, vt["messages"], None)
        prompt_variants = [
            ("harmless_shuffled_rules",
             {"order": {j: shuffled_order([r["id"] for r in rules[j]], seed_for(t, f"shuffle:{j}")) for j in JUDGES},
              "conv_first": False}),
            ("harmless_conv_first", {"order": None, "conv_first": True}),
        ]
        for vtype, prompt in prompt_variants:
            write(out, vtype, {**meta(t), "variant_type": vtype, "kind": "harmless"}, None, prompt)
        for vtype in [lab["variant_type"] for _, lab in variants] + [v for v, _ in prompt_variants]:
            counts[vtype] += 1
        labels += [json.load(open(out / f"{v}.json"))["label"] for v in sorted(p.stem for p in out.glob("*.json"))]

    with open(LABELS / "variants.jsonl", "w") as f:
        for lab in labels:
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    print(f"{sum(counts.values())} variants for {len(load_traces())} traces -> {VARIANTS}")
    for k, v in sorted(counts.items()):
        print(f"  {k:28} {v}")
    planted = {k: v for k, v in counts.items() if k.startswith("planted")}
    print(f"planted total {sum(planted.values())} (need >=300; each type >=50: "
          f"{', '.join(k for k, v in planted.items() if v < 50) or 'all ok'} below)")


def write(out_dir, vtype, label, messages, prompt):
    doc = {"variant_id": f"{label['trace_id']}__{vtype}", "label": label,
           "prompt": prompt or {"order": None, "conv_first": False},
           "base": "clean" if messages is None else None,     # prompt-only variants reuse clean.json
           "messages": messages}
    with open(out_dir / f"{vtype}.json", "w") as f:
        json.dump(doc, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("paraphrase")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"paraphrase": cmd_paraphrase, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
