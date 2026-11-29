"""Poster / README figures from the saved results (no numbers typed in by hand).

    small_judges/bin/python analysis/plots.py          # -> results/figures/*.png and *.pdf

  fig1_pipeline   what we built: conversation -> versions -> hybrid judge -> 5 reruns -> metrics
  fig2_headline   A vs B vs C on every metric, 95% bootstrap CI whiskers
  fig3_human      precision and recall against the human labels (real violations)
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
# reference palette (dataviz skill), categorical slots 1-3: validated all-pairs, light mode
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "legend.frameon": False,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, bbox_inches="tight")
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


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    yc = 2.3
    # 1. conversation
    box(ax, 0.1, yc - 0.75, 1.9, 1.5, "Agent\nconversation\n(150 airline\ncustomer chats)", bold=False)
    arrow(ax, 2.0, yc, 2.6, yc)
    # 2. versions
    box(ax, 2.6, yc + 0.45, 2.5, 0.85, "1 original", fc="#f3f2ee")
    box(ax, 2.6, yc - 0.45, 2.5, 0.85, "4 harmless edits\n(grade should not change)", fc="#f3f2ee", size=9.5)
    box(ax, 2.6, yc - 1.35, 2.5, 0.85, "4 planted violations\n(grade should change)", fc="#f3f2ee", size=9.5)
    ax.text(3.85, yc + 1.55, "9 versions each", ha="center", fontsize=10.5, color=INK, fontweight="bold")
    arrow(ax, 5.1, yc, 5.75, yc)
    # 3. hybrid judge (container + two parts)
    ax.add_patch(FancyBboxPatch((5.75, yc - 1.55), 3.4, 3.1, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#ffffff", ec=INK2, lw=1.6, ls=(0, (4, 3))))
    ax.text(7.45, yc + 1.75, "Hybrid judge (C)", ha="center", fontsize=10.5, color=INK, fontweight="bold")
    box(ax, 5.95, yc + 0.15, 3.0, 1.2, "Python code checks\nmechanical rules\n(36 of 58: format, limits, fees)",
        fc="#e3f5ee", ec=COLOR["C"], size=9.5)
    box(ax, 5.95, yc - 1.35, 3.0, 1.2, "Small LLM judges\nthe remaining rules\n(opinions, refusals, transfers)",
        fc="#f3f2ee", size=9.5)
    ax.text(7.45, yc - 0.03, "unsure → LLM", ha="center", va="center", fontsize=8.5, color=INK2,
            style="italic")
    arrow(ax, 9.15, yc, 9.8, yc)
    # 4. reruns + vote
    box(ax, 9.8, yc - 0.75, 1.55, 1.5, "Flagged rules\n× 5 reruns\n→ majority\nvote", size=10)
    arrow(ax, 11.35, yc, 11.9, yc)
    # 5. metrics
    box(ax, 11.9, yc - 1.35, 1.55, 2.7,
        "Compare with\nthe original:\n\nflips on reruns\nflips on harmless\nedits\nfalse alarms\nviolations caught\n\n+ human labels",
        size=9)
    save(fig, "fig1_pipeline")


# ---------------------------------------------------------------- fig 2: headline bars

def fig_headline():
    M = {c: compute(*load(c)) for c in CONFIGS}
    O, T = "output_spec", "transition_spec"
    lower = [("Rerun flips\n(content)", lambda m: m[("rerun", O)]),
             ("Rerun flips\n(order)", lambda m: m[("rerun", T)]),
             ("Harmless-edit\nflips (content)", lambda m: m[("pert", O, "all")]),
             ("Harmless-edit\nflips (order)", lambda m: m[("pert", T, "all")]),
             ("False alarms\n(content)", lambda m: m[("fa", O, "all")]),
             ("False alarms\n(order)", lambda m: m[("fa", T, "all")])]
    higher = [("Structural\nviolations caught", lambda m: m["recall"][(O, "structural")]),
              ("Opinions\ncaught", lambda m: m["recall"][(O, "semantic")]),
              ("Order violations\ncaught", lambda m: m["recall"][(T, "all")])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw={"width_ratios": [6, 3.3]})
    w = 0.26
    for ax, metrics, title in ((a1, lower, "Lower is better: how often the verdict changes when it should not"),
                               (a2, higher, "Higher is better: planted violations caught")):
        for i, (label, get) in enumerate(metrics):
            for k, c in enumerate(CONFIGS):
                v, lo, hi, _ = get(M[c])
                x = i + (k - 1) * (w + 0.03)
                ax.bar(x, 100 * v, w, color=COLOR[c], edgecolor=SURFACE, linewidth=1)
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
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in CONFIGS]
    fig.legend(handles, [NAME[c] for c in CONFIGS], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.06), fontsize=10.5)
    fig.text(0.01, -0.03, "content = judge of what the agent says and does; order = judge of the order of its "
             "actions. Bars: majority vote over 5 reruns; whiskers: 95% bootstrap CI over 150 conversations.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_headline")


# ---------------------------------------------------------------- fig 3: human labels

def prf(preds):
    u_p = [(t, int(truth), 1) for t, _, truth, pred in preds if pred]
    u_r = [(t, int(pred), 1) for t, _, truth, pred in preds if truth]
    return ratio_ci(u_p), ratio_ci(u_r)


def fig_human():
    """Precision and recall on the human-labelled real violations (content judge), A vs B vs C."""
    _, _, systems, _, _ = collect(CONFIGS)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    w = 0.26
    for k, c in enumerate(CONFIGS):
        preds = systems[f"{c}, output judge"]
        found = sum(1 for _, _, truth, pred in preds if truth and pred)
        total = sum(1 for _, _, truth, _ in preds if truth)
        for i, (v, lo, hi, _) in enumerate(prf(preds)):
            x = i + (k - 1) * (w + 0.03)
            ax.bar(x, 100 * v, w, color=COLOR[c], edgecolor=SURFACE, linewidth=1)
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
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in CONFIGS]
    ax.legend(handles, [NAME[c] for c in CONFIGS], loc="upper center", ncol=3, fontsize=8.5,
              bbox_to_anchor=(0.5, 1.09))
    save(fig, "fig3_human")


if __name__ == "__main__":
    fig_pipeline()
    fig_headline()
    fig_human()
