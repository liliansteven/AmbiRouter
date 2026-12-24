"""Step 8: overview figures (PNG) from the result tables of one report folder."""
import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report-dir", default="report")
ap.add_argument("--vague-label", default="Acronym ('CML')")
ap.add_argument("--clear-label", default="Full name ('chronic myeloid leukemia')")
ap.add_argument("--rq1-title", default="RQ1: same question, acronym vs. full name")
args = ap.parse_args()
rep = Path(load_config()["paths"]["work_dir"]) / args.report_dir
fig_dir = rep / "figures"
fig_dir.mkdir(exist_ok=True)

# blue and orange for the data, dark gray for text, light gray for the grid
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 160, "savefig.bbox": "tight"})
NAMES = {"llm_only": "LLM-only", "naive": "NaiveRAG", "graph": "GraphRAG", "hybrid": "HybridRAG",
         "iterative": "IterativeRAG"}

# ---- RQ1: accuracy of each paradigm on the two versions of the same questions
d = pd.read_csv(rep / "rq1_counterfactual_gap.csv")
if d.n_pairs.min() >= 100:  # Legal has only 43 pairs, too few for a conclusion
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, r in d.iterrows():
        ax.plot([r.acc_vague * 100, r.acc_clear * 100], [i, i], color=GRAY, lw=2, zorder=1)
        ax.scatter(r.acc_vague * 100, i, s=70, color=ORANGE, zorder=2, edgecolor="white", linewidth=2,
                   label=args.vague_label if i == 0 else None)
        ax.scatter(r.acc_clear * 100, i, s=70, color=BLUE, zorder=2, edgecolor="white", linewidth=2,
                   label=args.clear_label if i == 0 else None)
        ax.annotate(f"{r.gap * 100:+.1f} points{'*' if r.mcnemar_p < 0.05 else ''}",
                    (max(r.acc_vague, r.acc_clear) * 100, i), xytext=(9, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=10)
    ax.margins(x=0.15)
    ax.set_yticks(range(len(d)), d.paradigm.map(NAMES))
    ax.invert_yaxis()
    ax.set_xlabel("Correct answers (%). Labels show the accuracy lost, * = McNemar p < 0.05.", fontsize=10)
    ax.set_title(args.rq1_title, loc="left", color=INK, fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(fig_dir / "rq1_counterfactual.png")

# ---- RQ1: tokens vs. accuracy for all policies
LIGHT = "#9cc7f5"
GROUPS = {"Fixed paradigms": (GRAY, {f"fixed_{p}": name for p, name in NAMES.items()}),
          "Published routers": (ORANGE, {"carag_3term": "CA-RAG", "adaptive_rag": "Adaptive-RAG"}),
          "Random, three-term, and learned routers": (LIGHT, dict.fromkeys(
              ["random", "utility_3term", "learned_noA", "learned_withA"], "")),
          "AmbiRouter": (BLUE, {"ambi_4term": "AmbiRouter without gate", "ambi_4term_gate": "AmbiRouter with gate"}),
          "Oracle (upper bound)": (INK, {"oracle": "Oracle"})}
s = pd.read_csv(rep / "router_comparison_test.csv").set_index("policy")
s["x"], s["y"] = s.mean_tokens / 1000, s.correct_rate * 100
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.margins(x=0.14, y=0.1)
labels = {}  # policies with the same result share one point and one label
for group, (color, policies) in GROUPS.items():
    ax.scatter(s.x[list(policies)], s.y[list(policies)], s=75, color=color, edgecolor="white", linewidth=1.5, label=group)
    for policy, name in policies.items():
        if name:
            labels.setdefault((round(s.x[policy], 2), round(s.y[policy], 1)), []).append(name)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
dots = {}  # labels must not cover the dot of another policy
for x, y in zip(s.x, s.y):
    px, py = ax.transData.transform((x, y))
    dots[round(x, 2), round(y, 1)] = Bbox.from_extents(px - 6, py - 6, px + 6, py + 6)
taken = []
for (x, y), names in sorted(labels.items(), key=lambda item: -item[0][1]):
    for dx, dy, ha, va in [(7, 3, "left", "bottom"), (7, -3, "left", "top"), (-7, 3, "right", "bottom"),
                           (-7, -3, "right", "top"), (7, 14, "left", "bottom"), (7, -14, "left", "top")]:
        text = ax.annotate("\n".join(names), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                           fontsize=9, color=INK)
        box = text.get_window_extent(renderer)
        others = taken + [dot for position, dot in dots.items() if position != (x, y)]
        if not any(box.overlaps(other) for other in others):  # first position that covers nothing else
            break
        text.remove()
    else:
        ax.add_artist(text)
    taken.append(box)
ax.set_xlabel("Mean tokens per question (thousands)")
ax.set_ylabel("Correct answers (%)")
ax.set_title("Accuracy vs. tokens on the test questions (up and left is better)", loc="left", color=INK, fontsize=12)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=9)
fig.savefig(fig_dir / "accuracy_vs_tokens.png")

# ---- RQ3: hallucinations vs. coverage of the abstain gate
c = pd.read_csv(rep / "rq3_risk_coverage.csv").sort_values("coverage")
if c.coverage.nunique() > 1:  # nothing to draw where calibration keeps the gate inactive
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(c.coverage * 100, c.hallucination_rate * 100, color=BLUE, lw=2, marker="o", ms=5, markeredgecolor="white")
    ax.set_xlabel("Coverage: questions answered (%)")
    ax.set_ylabel("Hallucinated answers (% of all)")
    ax.set_title("RQ3: hallucinations vs. coverage of the abstain gate", loc="left", color=INK, fontsize=12)
    fig.savefig(fig_dir / "rq3_risk_coverage.png")

# ---- effect of the ambiguity weight
w = pd.read_csv(rep / "weight_sweep.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, column, title in zip(axes, ["share_naive", "correct_rate"], ["Questions sent to NaiveRAG (%)", "Correct answers (%)"]):
    ax.plot(w.w_A, w[column] * 100, color=BLUE, lw=2, marker="o", ms=5, markeredgecolor="white")
    middle = w[column].mean() * 100
    if w[column].nunique() == 1:  # no effect: show a flat line on a readable scale
        ax.set_ylim(middle - 5, middle + 5)
    ax.set_xlabel("Ambiguity weight $w_A$")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(fig_dir / "weight_sweep.png")
print("figures ->", fig_dir)
