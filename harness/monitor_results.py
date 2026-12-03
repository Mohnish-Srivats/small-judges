"""How far a config run has got: calls done / left, per-node speed, errors, and an ETA.

    small_judges/bin/python harness/monitor_results.py                 # A
    small_judges/bin/python harness/monitor_results.py --config B
    watch -n 60 small_judges/bin/python harness/monitor_results.py     # live
"""
import argparse
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="A")
    ap.add_argument("--window", type=int, default=30, help="minutes used for the speed / ETA")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(REPO / "harness" / "configs" / f"{args.config}.yaml"))
    res = REPO / "results" / cfg["name"]

    total = sum(1 for _ in open(REPO / "data" / "labels" / "variants.jsonl")) * len(cfg["judges"]) * cfg["reruns"]
    done, errors, recent, per_file = set(), Counter(), defaultdict(int), {}
    now = datetime.now()
    since = now - timedelta(minutes=args.window)
    for f in sorted(res.glob("calls*.jsonl")):
        n = 0
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r["variant_id"], r["judge"], r["rerun"])
            if r["error"] is None:
                if key not in done:
                    done.add(key)
                    n += 1
                    if datetime.fromisoformat(r["time"]) >= since:
                        recent[f.stem] += 1
            else:
                errors[r["error"][:60]] += 1
        per_file[f.stem] = n
    import sys
    sys.path.insert(0, str(REPO / "harness"))
    from run import MAX_PARSE_ATTEMPTS, call_status     # same rule as the harness
    exhausted = call_status(res, cfg.get("max_parse_attempts", MAX_PARSE_ATTEMPTS))[1]
    left = total - len(done) - len(exhausted)
    rate = sum(recent.values()) / args.window          # calls per minute, all workers
    eta = (now + timedelta(minutes=left / rate)).strftime("%a %H:%M") if rate else "-"

    print(f"{now:%Y-%m-%d %H:%M}  {cfg['name']}")
    print(f"  done {len(done):>6} / {total}  ({100 * len(done) / total:.1f}%)   "
          f"failed for good {len(exhausted)} (unparseable twice)   left {left}")
    print(f"  speed (last {args.window} min) {rate:.1f} calls/min   ETA {eta}")
    print("  per worker file (done total / last %d min):" % args.window)
    for k, n in per_file.items():
        print(f"    {k:<28} {n:>6} / {recent[k]}")
    claims = res / "claims"
    if claims.exists():
        owners = Counter((d / "owner").read_text().strip() for d in claims.iterdir() if (d / "owner").exists())
        print(f"  traces claimed: {sum(owners.values())}  by " + ", ".join(f"{o} ({n})" for o, n in owners.items()))
    try:
        q = subprocess.run(["squeue", "--me", "-h", "-o", "%i %T %N %L"], capture_output=True, text=True).stdout
        print("  slurm jobs (id state node time-left):")
        for line in q.strip().splitlines():
            print("    " + line)
    except FileNotFoundError:
        pass
    if errors:
        print(f"  failed calls logged (retried automatically): {sum(errors.values())}")


if __name__ == "__main__":
    main()
