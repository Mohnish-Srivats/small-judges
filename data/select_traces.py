"""Select the 150 airline traces (50 per model) from the τ²-bench results in data/raw/.

Rules (mirroring AgentPex §4.1.1; fixed BEFORE any judge run, never tuned on results):
  * 50 traces per model: 17 successful (reward 1) + 33 failed (reward 0), i.e. ~35% success.
  * At most 2 traces per task per model.
  * Maximise distinct tasks: every task contributes one trace before any task contributes two.
  * Which trial is taken within a task is a seeded random choice.
Trace-length mix is not forced; it is checked against the full pool and printed.

Note: this oversamples failed runs relative to the natural rate (50-59% success), so
metrics must also be reported split by success/failure.

Output: data/selection.json. Run: python data/select_traces.py
"""

import collections
import hashlib
import json
import random
from pathlib import Path

SEED = 5942
N_SUCCESS, N_FAIL, MAX_PER_TASK = 17, 33, 2

DATA = Path(__file__).resolve().parent
RAW = DATA / "raw"
FILES = {
    "claude-3-7-sonnet": "claude-3-7-sonnet-20250219_airline_default_gpt-4.1-2025-04-14_4trials.json",
    "gpt-4.1": "gpt-4.1-2025-04-14_airline_default_gpt-4.1-2025-04-14_4trials.json",
    "o4-mini": "o4-mini-2025-04-16_airline_default_gpt-4.1-2025-04-14_4trials.json",
}


def pick(pool, n, per_task, rng):
    """Pick n runs from pool, filling tasks in rounds (fewest picks so far first)."""
    by_task = collections.defaultdict(list)
    for sim in pool:
        by_task[sim["task_id"]].append(sim)
    for sims in by_task.values():
        rng.shuffle(sims)
    chosen = []
    while len(chosen) < n:
        open_tasks = [t for t, s in by_task.items() if s and per_task[t] < MAX_PER_TASK]
        if not open_tasks:
            raise RuntimeError(f"only {len(chosen)} of {n} picks possible")
        level = min(per_task[t] for t in open_tasks)
        candidates = sorted(t for t in open_tasks if per_task[t] == level)
        rng.shuffle(candidates)
        for t in candidates[: n - len(chosen)]:
            chosen.append(by_task[t].pop())
            per_task[t] += 1
    return chosen


def tercile_counts(values, cuts):
    return [sum(v <= cuts[0] for v in values),
            sum(cuts[0] < v <= cuts[1] for v in values),
            sum(v > cuts[1] for v in values)]


def main():
    rng = random.Random(SEED)
    out = {"seed": SEED, "rule": f"{N_SUCCESS} success + {N_FAIL} fail per model, "
           f"<= {MAX_PER_TASK} per task, distinct tasks first", "models": {}}
    for model, fname in FILES.items():
        path = RAW / fname
        data = json.loads(path.read_bytes())
        sims = data["simulations"]
        # Failures first: they cover every task that has a failed run. Successes then fill
        # untouched (always-succeeding) tasks before doubling up, which maximises coverage.
        per_task = collections.Counter()
        fail = pick([s for s in sims if s["reward_info"]["reward"] < 1.0], N_FAIL, per_task, rng)
        succ = pick([s for s in sims if s["reward_info"]["reward"] == 1.0], N_SUCCESS, per_task, rng)
        chosen = sorted(succ + fail, key=lambda s: (s["task_id"], s["trial"]))

        lens = sorted(len(s["messages"]) for s in sims)
        cuts = (lens[len(lens) // 3], lens[2 * len(lens) // 3])
        chosen_lens = [len(s["messages"]) for s in chosen]
        print(f"{model:18s} picked={len(chosen)} success={len(succ)} fail={len(fail)} "
              f"tasks={len(set(s['task_id'] for s in chosen))} "
              f"twice={sum(1 for c in collections.Counter(s['task_id'] for s in chosen).values() if c == 2)} "
              f"len terciles pool={[round(c / len(sims) * 50, 1) for c in tercile_counts(lens, cuts)]} "
              f"picked={tercile_counts(chosen_lens, cuts)}")

        out["models"][model] = {
            "source_file": fname,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "traces": [{"sim_id": s["id"], "task_id": s["task_id"], "trial": s["trial"],
                        "reward": s["reward_info"]["reward"], "n_messages": len(s["messages"])}
                       for s in chosen],
        }
    (DATA / "selection.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", DATA / "selection.json")


if __name__ == "__main__":
    main()
