"""Run one config on the frozen variants: every (variant, judge, rerun) is one judge call, logged
as one JSONL row in results/<config>/calls.jsonl.

    small_judges/bin/python harness/run.py --config harness/configs/A.yaml --pilot
    small_judges/bin/python harness/run.py --config harness/configs/A.yaml --variants clean
    small_judges/bin/python harness/run.py --config harness/configs/A.yaml          # everything

Resumes: rows that already succeeded are skipped, so a crash or rate limit costs nothing.
A failed call is logged with its error (never dropped) and retried on the next run.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from judges.hybrid_judge import hybrid_judge  # noqa: E402
from judges.llm_judge import Backend, judge, load_rules  # noqa: E402

VARIANTS = REPO / "data" / "variants"
PILOT_SEED, PILOT_PER_MODEL = 5942, 10


def load_env():
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def pilot_traces():
    """30 traces: 10 per agent model, seeded (fixed before any judge run)."""
    by_model = {}
    for d in sorted(VARIANTS.iterdir()):
        if (d / "clean.json").exists():
            lab = json.load(open(d / "clean.json"))["label"]
            by_model.setdefault(lab["model_key"], []).append(d.name)
    rng = random.Random(PILOT_SEED)
    return {t for m in sorted(by_model) for t in rng.sample(by_model[m], PILOT_PER_MODEL)}


def load_variants(traces=None, types=None):
    out = []
    for d in sorted(VARIANTS.iterdir()):
        if not d.is_dir() or (traces and d.name not in traces):
            continue
        clean = None
        for f in sorted(d.glob("*.json")):
            v = json.load(open(f))
            if types and v["label"]["variant_type"] not in types:
                continue
            if v["base"] == "clean":
                clean = clean or json.load(open(d / "clean.json"))["messages"]
                v["messages"] = clean
            out.append(v)
    return out


# A parse failure is the model's answer, so it is retried only once (then kept as a failed
# verdict and reported); call errors (server down, timeout) are retried until they succeed.
MAX_PARSE_ATTEMPTS = 2
PARSE_ERRORS = ("empty response", "could not parse JSON", "missing or non-numeric score", "missing violated_rules")


def call_status(res_dir, max_parse_attempts=MAX_PARSE_ATTEMPTS):
    """-> (done, exhausted): call keys (variant_id, judge, rerun) that succeeded in any
    calls*.jsonl in res_dir (sharded workers write one file each), and keys that never succeeded
    and failed to parse max_parse_attempts times. A half-written last line is skipped."""
    done, parse_fails = set(), Counter()
    for f in sorted(Path(res_dir).glob("calls*.jsonl")) if Path(res_dir).exists() else []:
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r["variant_id"], r["judge"], r["rerun"])
            if r["error"] is None:
                done.add(key)
            elif r["error"].startswith(PARSE_ERRORS):
                parse_fails[key] += 1
    exhausted = {k for k, n in parse_fails.items() if n >= max_parse_attempts and k not in done}
    return done, exhausted


def cost(usage, price):
    if not usage:
        return 0.0
    cached = usage.get("cached_tokens") or 0
    return round(((usage["prompt_tokens"] - cached) * price["input"] + cached * price["cached_input"]
                  + usage["completion_tokens"] * price["output"]) / 1e6, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pilot", action="store_true", help="only the 30 pilot traces")
    ap.add_argument("--variants", nargs="*", help="only these variant types, e.g. clean")
    ap.add_argument("--traces", nargs="*", help="only these trace IDs")
    ap.add_argument("--reruns", type=int, help="override the config's rerun count")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--out", help="default results/<config name>/calls.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="count the calls, make none")
    ap.add_argument("--todo", action="store_true", help="print '<trace_id> <calls left>' per trace, make none")
    args = ap.parse_args()

    load_env()
    cfg = yaml.safe_load(open(args.config))
    hybrid = bool(cfg.get("hybrid"))
    hopts = cfg.get("hybrid_options") or {}
    reruns = args.reruns or cfg["reruns"]
    traces = set(args.traces or []) | (pilot_traces() if args.pilot else set())
    variants = load_variants(traces or None, set(args.variants) if args.variants else None)
    out = Path(args.out or REPO / "results" / cfg["name"] / "calls.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    done, exhausted = call_status(out.parent, cfg.get("max_parse_attempts", MAX_PARSE_ATTEMPTS))
    if args.todo:                                   # used by scripts/run_config_worker.sh
        left = Counter(v["label"]["trace_id"] for v in variants for j in cfg["judges"] for k in range(reruns)
                       if (v["variant_id"], j, k) not in done | exhausted)
        for t, n in left.most_common():
            print(t, n)
        return
    rules = {j: load_rules(j) for j in cfg["judges"]}
    jobs = [(v, j, k) for v in variants for j in cfg["judges"] for k in range(reruns)
            if (v["variant_id"], j, k) not in done | exhausted]
    print(f"{cfg['name']}: {len(variants)} variants x {len(cfg['judges'])} judges x {reruns} reruns; "
          f"{len(done)} already done, {len(exhausted)} unparseable after {cfg.get('max_parse_attempts', MAX_PARSE_ATTEMPTS)} "
          f"tries (kept as failed), {len(jobs)} to run -> {out}", flush=True)
    if args.dry_run or not jobs:
        return

    be = Backend(cfg["model"], base_url=os.environ.get("JUDGE_BASE_URL") or cfg.get("base_url"), temperature=cfg["temperature"], **(cfg.get("extra") or {}))
    lock, stats, t0 = threading.Lock(), Counter(), time.time()

    def run(job):
        v, j, k = job
        p = v["prompt"]
        kw = dict(order=(p.get("order") or {}).get(j), conv_first=p.get("conv_first", False))
        if hybrid:     # code decides the rules it can; the LLM judges the rest (judges/hybrid_judge.py)
            r, extra = hybrid_judge(be, j, rules[j], v["messages"], mask_ids=bool(hopts.get("mask_ids")),
                                    gate=bool(hopts.get("gate")), **kw)
        else:
            r, extra = judge(be, j, rules[j], v["messages"], **kw), {}
        lab = v["label"]
        row = {"config": cfg["name"], "model": cfg["model"], "variant_id": v["variant_id"],
               "trace_id": lab["trace_id"], "model_key": lab["model_key"], "variant_type": lab["variant_type"],
               "kind": lab["kind"], "judge": j, "rerun": k, "score": r.score, "flagged_ids": r.violated_ids,
               "llm_ids": r.llm_ids, "checker_ids": r.checker_ids, "invalid_refs": r.invalid_refs,
               "usage": r.usage, "latency_s": r.latency_s, "attempts": r.attempts,
               "finish_reason": r.finish_reason, "cost_usd": cost(r.usage, cfg["price_per_mtok"]),
               "prompt_sha256": r.prompt_sha256, "position_ids": r.position_ids,
               "error": r.error, "parse_fallback": r.parse_fallback, "raw_text": r.raw_text, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["error" if r.error else "ok"] += 1
            n = stats["ok"] + stats["error"]
            if n % 20 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} calls, {stats['error']} errors, {el/60:.1f} min, "
                      f"~{el / n * (len(jobs) - n) / 60:.0f} min left", flush=True)

    with ThreadPoolExecutor(args.concurrency or cfg.get("concurrency", 4)) as ex:
        for fut in as_completed([ex.submit(run, job) for job in jobs]):
            fut.result()
    print(f"done: {stats['ok']} ok, {stats['error']} errors (rerun the same command to retry errors)")


if __name__ == "__main__":
    main()
