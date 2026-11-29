"""Score the code checker and each config against the hand labels (traces 01-15, clean traces).

    small_judges/bin/python analysis/score_labels.py --configs A B C   # -> results/hand_labels.md

Labels: data/labels/hand/label_sheet_1.xlsx (26 code-checked output rules; "Also covers" names the
transition twin, which gets the same label). Truth = "violated"; "not violated" and "not
applicable" are both negatives; "unsure" and blank rows are skipped.

Systems scored on the same rows:
  checker        judges/structural_checks.py alone; UNSURE = abstains (counted, not scored)
  <config>       majority-vote verdict on the clean trace (output judge on O rules,
                 transition judge on the T twins)
CIs: 95% bootstrap over traces.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.bootstrap import ratio_ci  # noqa: E402
from analysis.metrics import load, verdicts, pct  # noqa: E402
from judges.structural_checks import check_trace, VIOLATED, UNSURE  # noqa: E402

SHEET = REPO / "data" / "labels" / "hand" / "label_sheet_1.xlsx"
MAX_TRACE = 15                      # decided 2026-11-19: only traces 01-15 are labelled
TRUTH = {"violated": True, "not violated": False, "not applicable": False}


def read_labels():
    wb = openpyxl.load_workbook(SHEET)
    tid = {int(r[0]): r[3] for r in wb["Traces"].iter_rows(min_row=2, values_only=True) if r[0]}
    rows, skipped = [], Counter()
    for r in wb["Labels"].iter_rows(min_row=2, values_only=True):
        if not r[0] or int(r[0]) > MAX_TRACE:
            continue
        lab = (r[8] or "").strip().lower()
        if lab not in TRUTH:
            skipped[lab or "blank"] += 1
            continue
        rows.append({"n": int(r[0]), "trace": tid[int(r[0])], "rule": r[3], "twin": r[4],
                     "label": lab, "truth": TRUTH[lab]})
    return rows, skipped


def score(preds):
    """preds: [(trace, rule, truth, pred)] -> dict of CIs and counts."""
    u = defaultdict(list)
    c = Counter()
    for t, _, truth, pred in preds:
        c[(truth, pred)] += 1
        u["agree"].append((t, 1 if truth == pred else 0, 1))
        if pred:
            u["precision"].append((t, 1 if truth else 0, 1))
        if truth:
            u["recall"].append((t, 1 if pred else 0, 1))
    tp, fp, fn = c[(True, True)], c[(False, True)], c[(True, False)]
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"n": len(preds), "tp": tp, "fp": fp, "fn": fn, "tn": c[(False, False)], "f1": f1,
            **{k: ratio_ci(u[k]) for k in ("precision", "recall", "agree")}}


def collect(configs):
    """-> rows, skipped, systems {name: [(trace, rule, truth, pred)]}, abstain, missing"""
    rows, skipped = read_labels()
    systems = {}

    # checker alone
    abstain = Counter()
    preds = []
    for t in sorted({r["trace"] for r in rows}):
        msgs = json.load(open(REPO / "data" / "variants" / t / "clean.json"))["messages"]
        out = check_trace(msgs)
        for r in (r for r in rows if r["trace"] == t):
            v = out[r["rule"]].label
            if v == UNSURE:
                abstain[r["rule"]] += 1
                continue
            preds.append((t, r["rule"], r["truth"], v == VIOLATED))
    systems["Code checker (alone)"] = preds

    missing = {}
    for cfg in configs:
        if not (REPO / "results" / cfg).exists():
            continue
        V = verdicts(load(cfg)[1])
        for judge, field in (("output_spec", "rule"), ("transition_spec", "twin")):
            preds, miss = [], 0
            for r in rows:
                rule = r[field]
                if not rule:
                    continue
                v = V.get((f"{r['trace']}__clean", judge))
                if v is None:
                    miss += 1
                    continue
                preds.append((r["trace"], rule, r["truth"], rule in v["flags"]))
            name = f"{cfg}, {'output' if judge == 'output_spec' else 'transition'} judge"
            systems[name], missing[name] = preds, miss
    return rows, skipped, systems, abstain, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--out", default=str(REPO / "results" / "hand_labels.md"))
    args = ap.parse_args()
    rows, skipped, systems, abstain, missing = collect(args.configs)
    per_rule = defaultdict(dict)   # rule -> system -> (agree, n)

    for name, preds in systems.items():
        for _, rule, truth, pred in preds:
            key = rule if rule.startswith("O") else next(r["rule"] for r in rows if r["twin"] == rule)
            a, n = per_rule[key].get(name, (0, 0))
            per_rule[key][name] = (a + (truth == pred), n + 1)

    S = {k: score(v) for k, v in systems.items()}
    lab_counts = Counter(r["label"] for r in rows)
    L = ["# Hand labels: checker and judges vs human", "",
         f"Traces 01–{MAX_TRACE:02d} (clean), {len({r['trace'] for r in rows})} traces, "
         f"{len(rows)} labelled (trace, rule) rows: " + ", ".join(f"{v} {k}" for k, v in lab_counts.most_common())
         + ". Skipped: " + (", ".join(f"{v} {k}" for k, v in skipped.items()) or "none") + ".", "",
         "Positive = the human labelled the rule *violated*; *not violated* and *not applicable* are "
         "negatives. Config verdicts are the majority vote over the reruns on the clean trace. The checker "
         "was written on the other 120 traces and frozen before labelling, so these traces are unseen. "
         "Brackets = 95% bootstrap CI over traces.", "",
         "| System | Rows scored | Precision | Recall | F1 | Agreement | TP / FP / FN / TN |",
         "|---|---|---|---|---|---|---|"]
    for name, s in S.items():
        L.append(f"| {name} | {s['n']} | {pct(s['precision'])} | {pct(s['recall'])} | {s['f1']:.2f} | "
                 f"{pct(s['agree'])} | {s['tp']} / {s['fp']} / {s['fn']} / {s['tn']} |")
    L += ["", f"Checker abstained (UNSURE, left to the LLM in C and D) on {sum(abstain.values())} rows: "
          + (", ".join(f"{k} ({v})" for k, v in sorted(abstain.items())) or "none") + "."]
    miss = {k: v for k, v in missing.items() if v}
    if miss:
        L.append("Rows with no clean verdict yet (run unfinished or < 3 usable reruns): "
                 + ", ".join(f"{k}: {v}" for k, v in miss.items()) + ".")
    L += ["", "Agreement is inflated by the many *not applicable* rows (easy negatives); precision and "
          "recall on the *violated* rows are the informative numbers.", "",
          "## Per rule (agreement with the human, rows agreeing / rows scored)", "",
          "| Rule | Human: violated | " + " | ".join(S) + " |", "|---|---|" + "---|" * len(S)]
    viol = Counter(r["rule"] for r in rows if r["truth"])
    for rule in sorted(per_rule):
        L.append(f"| {rule} | {viol[rule]} | " + " | ".join(
            (lambda x: f"{x[0]}/{x[1]}" if x else "–")(per_rule[rule].get(n)) for n in S) + " |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
