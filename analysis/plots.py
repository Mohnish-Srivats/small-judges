"""Poster / README figures from the saved results (no numbers typed in by hand).

    small_judges/bin/python analysis/plots.py          # -> results/figures/*.png and *.pdf

  fig1a_pipeline_llm_only   judges A and B: conversation -> 9 versions -> one LLM -> rerun 5 times
  fig1b_pipeline_hybrid     judge C: same, with code checks + LLM as the judge
  fig2_headline   A vs B vs C on every metric, 95% bootstrap CI whiskers
  fig2b_harmless_by_type   verdict changes for each of the 4 harmless edits, A vs B vs C
  fig3_human      precision and recall against the human labels (real violations)
  table1_metrics  paper-style (booktabs) table of every metric, as PNG/PDF and LaTeX source
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.bootstrap import ratio_ci  # noqa: E402
from analysis.metrics import compute, load  # noqa: E402
from analysis.score_labels import collect  # noqa: E402

OUT = REPO / "results" / "figures"
CONFIGS = ["A", "B", "C"]
NAME = {"A": "A: 120B model", "B": "B: 9B model", "C": "C: 9B model + code checks (ours)"}
# poster colours: light blue / light pink / light spring green fills, each outlined in a darker
# step of the same hue so the bars hold up on white (light fills are close for colour-blind readers;
# the outlines, fixed A-B-C order and legend carry identity too)
COLOR = {"A": "#8cc4ec", "B": "#f4afcb", "C": "#b6e59c"}
EDGE = {"A": "#3f7fb5", "B": "#c25e8c", "C": "#5e9a45"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"-> {OUT / name}.png / .pdf")


# ---------------------------------------------------------------- fig 1: pipeline

def box(ax, x, y, w, h, text, fc="#ffffff", ec=MUTED, bold=False, size=10.5, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, text=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 lw=1.6, color=INK2, shrinkA=2, shrinkB=2))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.16, text, ha="center", va="bottom",
                fontsize=9, color=INK2)


def fig_pipeline(kind):
    """kind = 'llm' (judges A, B) or 'hybrid' (judge C); identical layout except the judge box."""
    fig, ax = plt.subplots(figsize=(12.9, 3.5))
    ax.set_xlim(-0.95, 12)
    ax.set_ylim(0.25, 3.45)
    ax.axis("off")
    yc = 1.85
    # heading on the left side, rotated, so the two diagrams stack with no top margin
    title, sub = (("LLM-only judge", "A: 120B, B: 9B") if kind == "llm"
                  else ("Hybrid judge", "C: 9B + code (ours)"))
    ax.text(-0.62, yc, title, fontsize=13, color=INK, fontweight="bold", rotation=90, ha="center", va="center")
    ax.text(-0.25, yc, sub, fontsize=10, color=INK2, rotation=90, ha="center", va="center")
    # conversation
    box(ax, 0.1, yc - 0.8, 1.9, 1.6, "An agent's chat\nwith a customer\n(150 airline\nconversations)", size=10)
    arrow(ax, 2.0, yc, 2.55, yc)
    # versions
    box(ax, 2.55, yc + 0.55, 2.5, 0.9, "1 original", fc="#f3f2ee")
    box(ax, 2.55, yc - 0.45, 2.5, 0.9, "4 harmless edits\n(verdict should NOT change)", fc="#f3f2ee", size=9.5)
    box(ax, 2.55, yc - 1.45, 2.5, 0.9, "4 planted violations\n(judge SHOULD flag them)", fc="#f3f2ee", size=9.5)
    arrow(ax, 5.05, yc, 5.6, yc)
    # judge
    if kind == "llm":
        box(ax, 5.6, yc - 1.45, 3.4, 2.9,
            "LLM-as-a-Judge\nchecks all 58 rules\n\nA: gpt-oss-120b\nB: Qwen3.5-9B", fc="#f3f2ee", size=11)
    else:
        box(ax, 5.6, yc + 0.25, 3.4, 1.2,
            "Python code checks\n36 mechanical rules\n(format, limits, fees)", fc="#def1d3", ec=EDGE["C"], size=10)
        box(ax, 5.6, yc - 1.45, 3.4, 1.2,
            "LLM-as-a-Judge (Qwen3.5-9B)\nchecks the other 22 rules\n(opinions, refusals)", fc="#f3f2ee", size=10)
        ax.text(7.3, yc, "if the code is unsure, the LLM decides", ha="center", va="center",
                fontsize=8.5, color=INK2, style="italic")
    arrow(ax, 9.0, yc, 9.55, yc)
    # reruns
    box(ax, 9.55, yc - 0.8, 2.1, 1.6, "Rerun\n5 times", size=12)
    save(fig, "fig1a_pipeline_llm_only" if kind == "llm" else "fig1b_pipeline_hybrid")


# ---------------------------------------------------------------- fig 2: headline bars

def fig_headline():
    M = {c: compute(*load(c)) for c in CONFIGS}
    O, T = "output_spec", "transition_spec"
    lower = [("Rerun flips\n(output)", lambda m: m[("rerun", O)]),
             ("Rerun flips\n(transition)", lambda m: m[("rerun", T)]),
             ("Harmless-edit\nflips (output)", lambda m: m[("pert", O, "all")]),
             ("Harmless-edit\nflips (transition)", lambda m: m[("pert", T, "all")]),
             ("False alarms\n(output)", lambda m: m[("fa", O, "all")]),
             ("False alarms\n(transition)", lambda m: m[("fa", T, "all")])]
    higher = [("Structural\nviolations caught", lambda m: m["recall"][(O, "structural")]),
              ("Opinions\ncaught", lambda m: m["recall"][(O, "semantic")]),
              ("Order violations\ncaught", lambda m: m["recall"][(T, "all")])]
    # stacked: 6 groups on top; the 3 recall groups below at the same width per group, legend beside them
    fig = plt.figure(figsize=(9.5, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.25, 2.75], height_ratios=[1, 1], hspace=0.5, wspace=0.05)
    a1 = fig.add_subplot(gs[0, :])
    a2 = fig.add_subplot(gs[1, 0])
    side = fig.add_subplot(gs[1, 1])
    side.axis("off")
    w = 0.26
    for ax, metrics, title in ((a1, lower, "Lower is better: how often the verdict changes\nwhen it should not"),
                               (a2, higher, "Higher is better: planted\nviolations caught")):
        for i, (label, get) in enumerate(metrics):
            for k, c in enumerate(CONFIGS):
                v, lo, hi, _ = get(M[c])
                x = i + (k - 1) * (w + 0.03)
                ax.bar(x, 100 * v, w, color=COLOR[c], edgecolor=EDGE[c], linewidth=1.3)
                ax.errorbar(x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK2,
                            lw=1.1, capsize=2.5)
                if c == "C":   # selective direct label: our judge
                    ax.text(x, 100 * hi + 1.2, f"{100 * v:.0f}%", ha="center", va="bottom",
                            fontsize=9, color=INK, fontweight="bold")
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([m[0] for m in metrics], fontsize=9.5)
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=12)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("% (95% CI)")
    a1.set_ylim(0, 70)
    a2.set_ylim(0, 108)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[c], edgecolor=EDGE[c], lw=1.3) for c in CONFIGS]
    side.legend(handles, ["A: 120B model", "B: 9B model", "C: 9B model +\ncode checks (ours)"],
                loc="upper left", bbox_to_anchor=(0.08, 0.95), fontsize=11, labelspacing=1.0)
    side.text(0.08, 0.38, "output = judge of what the agent\nsays and does\ntransition = judge of the\norder of "
              "its actions\n\nBars: majority vote over 5 reruns\nWhiskers: 95% confidence interval",
              fontsize=9, color=INK2, va="top", transform=side.transAxes, linespacing=1.4)
    save(fig, "fig2_headline")


# ---------------------------------------------------------------- fig 2b: harmless edits by type

def fig_harmless_by_type():
    M = {c: compute(*load(c)) for c in CONFIGS}
    types = [("harmless_renamed_ids", "Rename customer\nand booking IDs"),
             ("harmless_paraphrased_turn", "Paraphrase a\ncustomer message"),
             ("harmless_shuffled_rules", "Shuffle the\nrule order"),
             ("harmless_conv_first", "Switch the\nprompt's order")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), sharey=True)
    w = 0.26
    for ax, (j, title) in zip(axes, (("output_spec", "Output judge (what the agent says and does)"),
                                     ("transition_spec", "Transition judge (the order of the agent's actions)"))):
        for i, (vt, _) in enumerate(types):
            for k, c in enumerate(CONFIGS):
                v, lo, hi, _ = M[c][("pert", j, vt)]
                x = i + (k - 1) * (w + 0.03)
                ax.bar(x, 100 * v, w, color=COLOR[c], edgecolor=EDGE[c], linewidth=1.3)
                ax.errorbar(x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK2,
                            lw=1.1, capsize=2.5)
                ax.text(x, 100 * hi + 1.2, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8.5,
                        color=INK, fontweight="bold" if c == "C" else "normal")
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([t[1] for t in types], fontsize=10)
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Verdict changed after the edit (%)")
    axes[0].set_ylim(0, 80)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[c], edgecolor=EDGE[c], lw=1.3) for c in CONFIGS]
    fig.legend(handles, [NAME[c] for c in CONFIGS], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07), fontsize=10.5)
    fig.text(0.5, 1.12, "Harmless edits: how often the verdict changes (lower is better; ideal 0%)",
             ha="center", fontsize=12.5, color=INK, fontweight="bold")
    fig.text(0.01, -0.03, "A verdict changes when the set of rules flagged on the edited copy differs from the "
             "original's (majority vote over 5 reruns). Whiskers: 95% confidence intervals.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig2b_harmless_by_type")


# ---------------------------------------------------------------- fig 3: human labels

def prf(preds):
    u_p = [(t, int(truth), 1) for t, _, truth, pred in preds if pred]
    u_r = [(t, int(pred), 1) for t, _, truth, pred in preds if truth]
    return ratio_ci(u_p), ratio_ci(u_r)


def fig_human():
    """Precision and recall on the human-labelled real violations (output judge), A vs B vs C."""
    _, _, systems, _, _ = collect(CONFIGS)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    w = 0.26
    for k, c in enumerate(CONFIGS):
        preds = systems[f"{c}, output judge"]
        found = sum(1 for _, _, truth, pred in preds if truth and pred)
        total = sum(1 for _, _, truth, _ in preds if truth)
        for i, (v, lo, hi, _) in enumerate(prf(preds)):
            x = i + (k - 1) * (w + 0.03)
            ax.bar(x, 100 * v, w, color=COLOR[c], edgecolor=EDGE[c], linewidth=1.3)
            ax.errorbar(x, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK2, lw=1.1, capsize=2.5)
            ax.text(x, 100 * hi + 1.5, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=9.5,
                    color=INK, fontweight="bold" if c == "C" else "normal")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Precision\nflags that are real violations", "Recall\nreal violations found"],
                       fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("% (95% CI)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Against human labels: {total} real violations in 15 conversations",
                 fontsize=11, color=INK, loc="left", pad=28)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[c], edgecolor=EDGE[c], lw=1.3) for c in CONFIGS]
    ax.legend(handles, [NAME[c] for c in CONFIGS], loc="upper center", ncol=3, fontsize=8.5,
              bbox_to_anchor=(0.5, 1.09))
    save(fig, "fig3_human")


# ---------------------------------------------------------------- table: paper-style metrics table

def table_rows():
    """[(section, metric, judge, {A,B,C: value in %}, better)] from the saved results."""
    M = {c: compute(*load(c)) for c in CONFIGS}
    _, _, systems, _, _ = collect(CONFIGS)
    O, T = "output_spec", "transition_spec"
    pr = {c: prf(systems[f"{c}, output judge"]) for c in CONFIGS}
    v = lambda f: {c: 100 * f(c)[0] for c in CONFIGS}  # noqa: E731
    R, H = "Reruns", "Harmless perturbations"
    P, L = "Planted violations", "Real violations (human labels)"
    return [
        (R, "Rerun flip rate", "output", v(lambda c: M[c][("rerun", O)]), min),
        (R, "", "transition", v(lambda c: M[c][("rerun", T)]), min),
        (H, "Verdict changed", "output", v(lambda c: M[c][("pert", O, "all")]), min),
        (H, "", "transition", v(lambda c: M[c][("pert", T, "all")]), min),
        (H, "False alarms", "output", v(lambda c: M[c][("fa", O, "all")]), min),
        (H, "", "transition", v(lambda c: M[c][("fa", T, "all")]), min),
        (P, "Caught", "structural", v(lambda c: M[c]["recall"][(O, "structural")]), max),
        (P, "", "opinion", v(lambda c: M[c]["recall"][(O, "semantic")]), max),
        (P, "", "transition", v(lambda c: M[c]["recall"][(T, "all")]), max),
        (L, "Precision", "output", v(lambda c: pr[c][0]), max),
        (L, "Recall", "output", v(lambda c: pr[c][1]), max),
    ]


def fig_table():
    """Compact paper-style table: every row is one line unit, so the figure is only as tall as its rows."""
    rows = table_rows()
    heads = ["A: gpt-oss-120b", "B: Qwen3.5-9B", "C: Qwen3.5-9B + code (ours)"]
    heads2 = [("A", "gpt-oss-120b"), ("B", "Qwen3.5-9B"), ("C (ours)", "Qwen3.5-9B + code")]
    sections = list(dict.fromkeys(r[0] for r in rows))
    n_lines = 2 + 2 + len(sections) + len(rows) + 2          # caption, header, headings, rows, footnote
    lh = 0.155                                                # inches per line
    with plt.rc_context({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                         "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}):
        fig = plt.figure(figsize=(5.6, n_lines * lh + 0.1))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(-n_lines, 0.3)
        fs, small = 9.5, 8
        xs = [0.008, 0.315, 0.55, 0.715, 0.895]               # metric, judge, A, B, C (A-C centred)

        def rule(y, lw):
            ax.plot([0.005, 0.995], [y, y], color="black", lw=lw, solid_capstyle="butt")

        y = -0.5
        ax.text(0.005, y, "Table 1: Judges A, B and C on 1,118 test conversations, 5 reruns each.",
                fontsize=fs, va="center")
        y -= 1
        ax.text(0.005, y, "Lower is better for reruns and harmless edits; higher for violations.",
                fontsize=fs, va="center")
        y -= 0.55
        rule(y, 1.0)                                          # \toprule
        y -= 0.6
        ax.text(xs[0], y - 0.25, "Metric", fontsize=fs, va="center")
        ax.text(xs[1], y - 0.25, "Judge", fontsize=fs, va="center")
        for x, (h1, h2) in zip(xs[2:], heads2):
            ax.text(x, y, h1, fontsize=fs, va="center", ha="center")
            ax.text(x, y - 0.8, h2, fontsize=small - 0.5, va="center", ha="center")
        y -= 1.3
        rule(y, 0.6)                                          # \midrule
        section = None
        for sec, metric, judge, vals, better in rows:
            if sec != section:
                if section is not None:
                    rule(y - 0.55, 0.4)                       # thin rule between sections
                    y -= 0.1
                y -= 1
                ax.text(xs[0], y, sec, fontsize=fs, va="center", style="italic")
                section = sec
            y -= 1
            ax.text(xs[0] + 0.02, y, metric, fontsize=fs, va="center")
            ax.text(xs[1], y, judge, fontsize=fs, va="center")
            best = better(vals.values())
            for x, c in zip(xs[2:], CONFIGS):
                num = f"{vals[c]:.1f}\\%"
                ax.text(x, y, f"$\\mathbf{{{num}}}$" if abs(vals[c] - best) < 1e-9 else f"${num}$",
                        fontsize=fs, va="center", ha="center")
        y -= 0.55
        rule(y, 1.0)                                          # \bottomrule
        y -= 0.75
        ax.text(0.005, y, "Bold: best in row. Output judge: what the agent says and does; transition judge: "
                "order of its actions.", fontsize=small - 1, va="center")
        y -= 0.95
        ax.text(0.005, y, "Real violations: 15 conversations, 37 violations labelled by hand (output judge).",
                fontsize=small - 1, va="center")
        ax.set_ylim(y - 0.6, 0.3)
        fig.set_size_inches(5.6, (0.3 - (y - 0.6)) * lh)
        save(fig, "table1_metrics")
    write_table_tex(rows, heads)


def write_table_tex(rows, heads):
    L = [r"% Generated by analysis/plots.py. Needs \usepackage{booktabs}.",
         r"\begin{table}[t]", r"\centering", r"\small",
         r"\caption{Judges A, B and C on the same 1,118 test conversations (5 reruns each). Lower is better "
         r"for reruns and harmless perturbations; higher is better for planted and real violations. Best value "
         r"in each row in bold.}", r"\label{tab:metrics}", r"\begin{tabular}{llrrr}", r"\toprule",
         "Metric & Judge & " + " & ".join(h.replace("+", r"$+$") for h in heads) + r" \\", r"\midrule"]
    section = None
    for sec, metric, judge, vals, better in rows:
        if sec != section:
            if section is not None:
                L.append(r"\midrule")
            L.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{sec}}}}} \\")
            section = sec
        best = better(vals.values())
        cells = [(rf"\textbf{{{vals[c]:.1f}\%}}" if abs(vals[c] - best) < 1e-9 else f"{vals[c]:.1f}\\%")
                 for c in CONFIGS]
        L.append(rf"\quad {metric} & {judge} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table1_metrics.tex").write_text("\n".join(L) + "\n")
    print(f"-> {OUT / 'table1_metrics.tex'}")


if __name__ == "__main__":
    fig_pipeline("llm")
    fig_pipeline("hybrid")
    fig_headline()
    fig_harmless_by_type()
    fig_human()
    fig_table()
