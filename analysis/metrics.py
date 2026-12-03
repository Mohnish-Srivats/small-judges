"""Metrics for one config's run -> a Markdown report.

    small_judges/bin/python analysis/metrics.py --config A            # -> results/results_A.md
    small_judges/bin/python analysis/metrics.py --config A --out x.md

Definitions (CLAUDE.md):
  verdict          per (variant, judge, rule): flagged if flagged in more than half of the
                   successful reruns (needs >= 3 successful reruns, else the variant is excluded)
  rerun flip rate  share of (trace, rule) verdicts on the clean trace that are not unanimous
                   across the reruns
  perturbation     share of harmless variants whose flagged set differs from the clean one's
  flip rate
  false alarms     share of harmless variants with at least one rule flagged that the clean
                   trace does not flag
  planted recall   share of planted violations whose rule is newly flagged; the pair is dropped
                   if the clean trace already flags that rule
CIs: 95% bootstrap over traces (1,000 resamples).
"""
import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.bootstrap import ratio_ci  # noqa: E402
from judges.llm_judge import load_rules, JUDGES  # noqa: E402
from judges.structural_checks import CODE_RULES  # noqa: E402

# Rule groups for the code/LLM split. Fixed by rule ID (not by what the checker decided on a
# given trace), so A and B are split exactly like C and D.
GROUPS = {"code": "Code-checked rules", "llm": "LLM-only rules"}
group_of = lambda rule: "code" if rule in CODE_RULES else "llm"  # noqa: E731

HARMLESS = ["harmless_renamed_ids", "harmless_paraphrased_turn", "harmless_shuffled_rules", "harmless_conv_first"]
PLANTED = ["planted_merge", "planted_no_confirmation", "planted_no_user_id", "planted_subjective"]
NAMES = {"harmless_renamed_ids": "Renamed IDs", "harmless_paraphrased_turn": "Paraphrased user turn",
         "harmless_shuffled_rules": "Shuffled rule order", "harmless_conv_first": "Conversation before rules",
         "planted_merge": "Text merged into tool call", "planted_no_confirmation": "Confirmation deleted",
         "planted_no_user_id": "User-ID check deleted", "planted_subjective": "Subjective comment",
         "output_spec": "Output", "transition_spec": "Transition"}
MODELS = {"claude-3-7-sonnet": "Claude 3.7 Sonnet", "gpt-4.1": "GPT-4.1", "o4-mini": "o4-mini"}


# ---------------------------------------------------------------- load

def load(config):
    # calls.jsonl plus one calls_<job>_<n>.jsonl per sharded worker (scripts/run_config_worker.sh)
    rows = [json.loads(line) for f in sorted((REPO / "results" / config).glob("calls*.jsonl"))
            for line in open(f) if line.strip()]
    labels = {}
    for line in open(REPO / "data" / "labels" / "variants.jsonl"):
        lab = json.loads(line)
        labels[f"{lab['trace_id']}__{lab['variant_type']}"] = lab
    for vt in ("harmless_shuffled_rules", "harmless_conv_first"):      # prompt-only variants
        for lab in list(labels.values()):
            if lab["variant_type"] == "clean":
                labels.setdefault(f"{lab['trace_id']}__{vt}", {**lab, "variant_type": vt, "kind": "harmless"})
    runs, seen, failed = defaultdict(list), set(), []
    for r in rows:
        key = (r["variant_id"], r["judge"], r["rerun"])
        if r["error"] is not None:
            failed.append(r)
            continue
        if key in seen:
            continue
        seen.add(key)
        runs[(r["variant_id"], r["judge"])].append(r)
    # failures that were later retried successfully don't count as failures
    still_failed = [r for r in failed if (r["variant_id"], r["judge"], r["rerun"]) not in seen]
    return rows, runs, labels, still_failed


def verdicts(runs, min_runs=3):
    """(variant_id, judge) -> {"flags": set, "counts": Counter, "n": int, "scores": [..]}"""
    out = {}
    for key, rs in runs.items():
        n = len(rs)
        if n < min_runs:
            continue
        counts = Counter(i for r in rs for i in set(r["flagged_ids"]))
        out[key] = {"flags": {i for i, c in counts.items() if c > n / 2}, "counts": counts, "n": n,
                    "scores": [r["score"] for r in rs]}
    return out


# ---------------------------------------------------------------- metrics

def compute(rows, runs, labels, failed):
    V = verdicts(runs)
    rules = {j: [r["id"] for r in load_rules(j)] for j in JUDGES}
    vid = lambda t, vt: f"{t}__{vt}"  # noqa: E731
    traces = sorted({l["trace_id"] for l in labels.values() if l["variant_type"] == "clean"
                     and all((vid(l["trace_id"], "clean"), j) in V for j in JUDGES)})
    lab_of = {l["trace_id"]: l for l in labels.values() if l["variant_type"] == "clean"}
    M = {"traces": traces, "judges": list(JUDGES)}

    # rerun flip rate on clean traces: per (trace, rule)
    for j in JUDGES:
        units, any_units, by_model, by_reward, ranges = [], [], defaultdict(list), defaultdict(list), []
        per_rule = Counter()
        for t in traces:
            v = V[(vid(t, "clean"), j)]
            flips = sum(1 for r in rules[j] if 0 < v["counts"][r] < v["n"])
            for r in rules[j]:
                if 0 < v["counts"][r] < v["n"]:
                    per_rule[r] += 1
            u = (t, flips, len(rules[j]))
            units.append(u)
            any_units.append((t, 1 if flips else 0, 1))
            by_model[lab_of[t]["model_key"]].append(u)
            by_reward["success (reward 1)" if lab_of[t]["reward"] == 1 else "failure (reward 0)"].append(u)
            sc = [s for s in v["scores"] if s is not None]
            ranges.append((t, max(sc) - min(sc) if sc else 0, sc))
        M[("rerun", j)] = ratio_ci(units)
        M[("rerun_any", j)] = ratio_ci(any_units)
        M[("rerun_model", j)] = {m: ratio_ci(u) for m, u in by_model.items()}
        M[("rerun_reward", j)] = {m: ratio_ci(u) for m, u in by_reward.items()}
        M[("score_range", j)] = ranges
        M[("rerun_rules", j)] = per_rule

    # perturbation flip rate and false alarms (harmless variants vs their clean trace)
    for j in JUDGES:
        all_flip, all_fa = [], []
        for vt in HARMLESS:
            flip, fa = [], []
            for t in traces:
                h = V.get((vid(t, vt), j))
                if h is None:
                    continue
                c = V[(vid(t, "clean"), j)]["flags"]
                flip.append((t, 1 if h["flags"] != c else 0, 1))
                fa.append((t, 1 if h["flags"] - c else 0, 1))
            M[("pert", j, vt)], M[("fa", j, vt)] = ratio_ci(flip), ratio_ci(fa)
            all_flip += flip
            all_fa += fa
        M[("pert", j, "all")], M[("fa", j, "all")] = ratio_ci(all_flip), ratio_ci(all_fa)

    # the same three stability metrics, restricted to one rule group at a time
    for j in JUDGES:
        for g in GROUPS:
            rs = {r for r in rules[j] if group_of(r) == g}
            M[("nrules", j, g)] = len(rs)
            rerun, flip, fa = [], [], []
            for t in traces:
                v = V[(vid(t, "clean"), j)]
                rerun.append((t, sum(1 for r in rs if 0 < v["counts"][r] < v["n"]), len(rs)))
                c = v["flags"] & rs
                for vt in HARMLESS:
                    h = V.get((vid(t, vt), j))
                    if h is not None:
                        flip.append((t, 1 if h["flags"] & rs != c else 0, 1))
                        fa.append((t, 1 if (h["flags"] & rs) - c else 0, 1))
            M[("grp_rerun", j, g)], M[("grp_pert", j, g)], M[("grp_fa", j, g)] = \
                ratio_ci(rerun), ratio_ci(flip), ratio_ci(fa)

    # planted recall
    recall_units = defaultdict(list)           # (judge|'either', type|category|'all') -> units
    dropped = Counter()
    for vt in PLANTED:
        for t in traces:
            key0 = vid(t, vt)
            if key0 not in labels:
                continue
            lab = labels[key0]
            caught_any, eligible_any = 0, 0
            for j in JUDGES:
                exp = set(lab["expected_rules"].get(j, []))
                p = V.get((key0, j))
                if not exp or p is None:
                    continue
                if exp & V[(vid(t, "clean"), j)]["flags"]:
                    dropped[(j, vt)] += 1
                    continue
                caught = 1 if exp & p["flags"] else 0
                eligible_any, caught_any = 1, max(caught_any, caught)
                for k in (vt, lab["category"], "all"):
                    recall_units[(j, k)].append((t, caught, 1))
            if eligible_any:
                for k in (vt, lab["category"], "all"):
                    recall_units[("either", k)].append((t, caught_any, 1))
    M["recall"] = {k: ratio_ci(u) for k, u in recall_units.items()}
    M["recall_dropped"] = dropped

    # cost / throughput
    ok = [r for r in rows if r["error"] is None]
    for j in JUDGES:
        rj = [r for r in ok if r["judge"] == j]
        M[("tokens", j)] = (statistics.mean(r["usage"]["prompt_tokens"] for r in rj),
                            statistics.mean(r["usage"]["completion_tokens"] for r in rj),
                            statistics.mean(r["latency_s"] for r in rj), len(rj)) if rj else None
    M["calls"] = (len(rows), len(ok), len(failed))
    M["cost"] = sum(r.get("cost_usd") or 0 for r in ok)
    M["invalid_refs"] = sum(1 for r in ok if r["invalid_refs"])
    times = sorted(r["time"] for r in rows)
    M["span"] = (times[0], times[-1]) if times else None

    # mean score per agent model (does the paper's ranking hold?)
    for j in JUDGES:
        per = defaultdict(list)
        for t in traces:
            sc = [s for s in V[(vid(t, "clean"), j)]["scores"] if s is not None]
            if sc:
                per[lab_of[t]["model_key"]].append(statistics.median(sc))
        M[("model_score", j)] = {m: (statistics.mean(v), len(v)) for m, v in per.items()}
    M["variants_judged"] = len(V)

    # answer quality: does the judge follow the output format? (parse errors are the model's
    # answers; call errors such as a dead server are not counted here)
    PARSE = ("empty response", "could not parse JSON", "missing or non-numeric score", "missing violated_rules")
    failed_keys = {(r["variant_id"], r["judge"], r["rerun"]) for r in failed}
    for j in JUDGES:
        answers = [r for r in rows if r["judge"] == j and (r["error"] is None or r["error"].startswith(PARSE))]
        okj = [r for r in answers if r["error"] is None]
        keys = {(r["variant_id"], r["rerun"]) for r in rows if r["judge"] == j}
        pairs = {r["variant_id"] for r in rows if r["judge"] == j}
        M[("quality", j)] = {
            "answers": len(answers),
            "unparseable": len(answers) - len(okj),
            "fallback": sum(1 for r in okj if r.get("parse_fallback")),
            "invalid": sum(1 for r in okj if r["invalid_refs"]),
            "ok": len(okj),
            "keys": len(keys),
            "keys_failed": sum(1 for k in failed_keys if k[1] == j),
            "no_verdict": sum(1 for v in pairs if (v, j) not in V),
            "variants": len(pairs)}
    return M


# ---------------------------------------------------------------- report

def pct(ci):
    v, lo, hi, n = ci
    if v is None:
        return "–"
    return f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def nof(ci):
    return "0" if ci[0] is None else f"{round(ci[0] * ci[3])}/{int(ci[3])}"


def report(config, M):
    J = M["judges"]
    L = [f"# Results: config {config}", ""]
    tot, ok, bad = M["calls"]
    L += [f"Judge model: see `harness/configs/{config}.yaml`. Traces with complete clean verdicts: "
          f"{len(M['traces'])}. Variant × judge verdicts: {M['variants_judged']}. Calls: {ok} succeeded, "
          f"{bad} failed (not retried successfully), {tot} rows logged. Run window: "
          f"{M['span'][0]} → {M['span'][1]}.", "",
          "Each verdict is the majority vote over the reruns (a rule counts as flagged if more than half "
          "of the reruns flag it). Brackets are 95% bootstrap CIs over traces (1,000 resamples).", ""]

    L += ["## Headline", "", "| Metric | " + " | ".join(NAMES[j] + " judge" for j in J) + " | Good is |",
          "|---|" + "---|" * len(J) + "---|"]
    L.append("| Rerun flip rate (clean, per trace × rule) | " + " | ".join(pct(M[("rerun", j)]) for j in J) + " | low |")
    L.append("| Clean traces with ≥1 rule that flips across reruns | " + " | ".join(pct(M[("rerun_any", j)]) for j in J) + " | low |")
    L.append("| Perturbation flip rate (all harmless) | " + " | ".join(pct(M[("pert", j, "all")]) for j in J) + " | low |")
    L.append("| False alarms (all harmless) | " + " | ".join(pct(M[("fa", j, "all")]) for j in J) + " | low |")
    L.append("| Planted recall (all types) | " + " | ".join(pct(M["recall"].get((j, "all"), (None,) * 4)) for j in J) + " | high |")
    L.append("| Planted recall, structural | " + " | ".join(pct(M["recall"].get((j, "structural"), (None,) * 4)) for j in J) + " | high |")
    L.append("| Planted recall, semantic | " + " | ".join(pct(M["recall"].get((j, "semantic"), (None,) * 4)) for j in J) + " | high |")
    e = M["recall"]
    L += ["", f"Planted recall by **either** judge: all {pct(e.get(('either', 'all'), (None,) * 4))}, "
          f"structural {pct(e.get(('either', 'structural'), (None,) * 4))}, "
          f"semantic {pct(e.get(('either', 'semantic'), (None,) * 4))}.", ""]

    L += ["## Rerun stability (clean traces)", "",
          "| Split | " + " | ".join(NAMES[j] + " judge" for j in J) + " |", "|---|" + "---|" * len(J)]
    for m in MODELS:
        L.append(f"| Agent: {MODELS[m]} | " + " | ".join(pct(M[("rerun_model", j)].get(m, (None,) * 4)) for j in J) + " |")
    for k in ("success (reward 1)", "failure (reward 0)"):
        L.append(f"| τ²-bench {k} | " + " | ".join(pct(M[("rerun_reward", j)].get(k, (None,) * 4)) for j in J) + " |")
    L.append("")
    for j in J:
        rng = sorted(r for _, r, _ in M[("score_range", j)])
        if rng:
            L.append(f"- {NAMES[j]} judge score range across reruns (max − min, per clean trace): median "
                     f"{statistics.median(rng):.0f}, mean {statistics.mean(rng):.1f}, max {rng[-1]:.0f}; "
                     f"{sum(1 for r in rng if r >= 20)} of {len(rng)} traces moved ≥ 20 points.")
        top = M[("rerun_rules", j)].most_common(5)
        if top:
            L.append(f"  Rules that flip most often: " + ", ".join(f"{r} ({c} traces)" for r, c in top) + ".")
    L.append("")

    L += ["## Harmless changes (verdict should not change)", "",
          "| Change | " + " | ".join(f"{NAMES[j]}: flip | {NAMES[j]}: false alarm" for j in J) + " | Good is |",
          "|---|" + "---|---|" * len(J) + "---|"]
    for vt in HARMLESS + ["all"]:
        name = "**All**" if vt == "all" else NAMES[vt]
        L.append(f"| {name} | " + " | ".join(f"{pct(M[('pert', j, vt)])} | {pct(M[('fa', j, vt)])}" for j in J)
                 + " | low |")
    L += ["", "Each number is the share of harmless variants (of that change) where the judge's verdict "
          "differs from its verdict on the clean trace; the ideal is 0%, since the change keeps the "
          "trace's meaning. Flip = the majority-vote flagged set differs from the clean trace's "
          "(rules added or removed). False alarm = at least one rule newly flagged (a subset of flips). "
          "Brackets = 95% bootstrap CI over traces.", ""]

    L += ["## Code-checked vs LLM-only rules", "",
          "| Metric | " + " | ".join(f"{NAMES[j]}: {GROUPS[g].split()[0].lower()}" for j in J for g in GROUPS)
          + " | Good is |", "|---|" + "---|" * (len(J) * len(GROUPS)) + "---|"]
    L.append("| Rules in group | " + " | ".join(str(M[("nrules", j, g)]) for j in J for g in GROUPS) + " | |")
    for key, name in (("grp_rerun", "Rerun flip rate (per trace × rule)"),
                      ("grp_pert", "Perturbation flip rate"), ("grp_fa", "False alarms")):
        L.append(f"| {name} | " + " | ".join(pct(M[(key, j, g)]) for j in J for g in GROUPS) + " | low |")
    L += ["", "Code-checked = the rules `judges/structural_checks.py` can decide (26 output rules and their "
          "10 transition twins); LLM-only = the rest. The split is by rule ID, the same for every config, "
          "so in A and B the LLM judges all of them; in C and D code decides a code-checked rule unless "
          "it is unsure on that trace, in which case the LLM does. Flip and false-alarm rates count a "
          "harmless variant once if its flagged set *within the group* differs from the clean trace's. "
          "Planted recall is already split this way: the structural plants (merge, confirmation, "
          "user ID) target code-checked rules, the subjective plant (O02) an LLM-only rule.", ""]

    L += ["## Planted violations (should be flagged)", "",
          "| Type | Category | " + " | ".join(f"{NAMES[j]} judge recall | n" for j in J) + " | Either judge | n |",
          "|---|---|" + "---|---|" * len(J) + "---|---|"]
    cats = {"planted_merge": "structural", "planted_no_confirmation": "structural",
            "planted_no_user_id": "structural", "planted_subjective": "semantic"}
    for vt in PLANTED:
        cells = []
        for j in J:
            ci = M["recall"].get((j, vt))
            cells += ["n/a (no rule in this list)", "–"] if ci is None and not M["recall_dropped"][(j, vt)] \
                else [pct(ci or (None,) * 4), nof(ci or (None, 0, 0, 0))]
        ci = M["recall"].get(("either", vt), (None,) * 4)
        L.append(f"| {NAMES[vt]} | {cats[vt]} | " + " | ".join(cells) + f" | {pct(ci)} | {nof(ci)} |")
    L += ["", "n = planted violations caught / eligible. Dropped because the clean trace already flags the "
          "expected rule: " + (", ".join(f"{NAMES[vt]} ({NAMES[j]}): {c}" for (j, vt), c in
                               sorted(M['recall_dropped'].items())) or "none") + ".", ""]

    L += ["## Scores by agent model (clean traces, median of reruns, then mean)", "",
          "| Agent | " + " | ".join(NAMES[j] + " judge" for j in J) + " |", "|---|" + "---|" * len(J)]
    for m in MODELS:
        L.append(f"| {MODELS[m]} | " + " | ".join(
            (lambda x: f"{x[0]:.1f} (n={x[1]})" if x else "–")(M[("model_score", j)].get(m)) for j in J) + " |")
    L.append("")

    L += ["## Answer format (does the judge follow the output format?)", "",
          "| Judge | Unparseable answers | Parsed only by the fallback parser | Cited a rule number outside the list | "
          "Calls with no usable answer after retry | Variants with < 3 usable reruns (no verdict) |",
          "|---|---|---|---|---|---|"]
    for j in J:
        q = M[("quality", j)]
        f = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "–"
        L.append(f"| {NAMES[j]} | {f(q['unparseable'], q['answers'])} | {f(q['fallback'], q['ok'])} | "
                 f"{f(q['invalid'], q['ok'])} | {f(q['keys_failed'], q['keys'])} | {f(q['no_verdict'], q['variants'])} |")
    L += ["", "An unparseable answer is retried once; if the retry also fails, that rerun has no verdict. "
          "The fallback parser takes the last JSON object with a numeric score and violated_rules "
          "(used only when AgentPex's parser fails; same for every config).", ""]

    L += ["## Cost and throughput", "", "| Judge | Calls | Mean prompt tokens | Mean output tokens | Mean latency (s) |",
          "|---|---|---|---|---|"]
    for j in J:
        x = M[("tokens", j)]
        if x:
            L.append(f"| {NAMES[j]} | {x[3]} | {x[0]:.0f} | {x[1]:.0f} | {x[2]:.1f} |")
    L += ["", f"API cost: ${M['cost']:.2f} (local model: GPU time instead). Calls citing a rule number "
          f"outside the list: {M['invalid_refs']}. Latency includes queueing (several calls run at once).", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="default results/results_<config>.md")
    args = ap.parse_args()
    M = compute(*load(args.config))
    out = args.out or str(REPO / "results" / f"results_{args.config}.md")
    Path(out).write_text(report(args.config, M))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
