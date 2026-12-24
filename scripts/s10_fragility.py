"""Step 10: which RAG paradigms lose the most accuracy when a question becomes vaguer?

Combines the two comparisons of matched questions:
  acronym     'CML'      vs. 'chronic myeloid leukemia'   (report/rq1_counterfactual_gap.csv)
  vague name  'leukemia' vs. 'CML'                        (report_vague/rq1_counterfactual_gap.csv)
gap = acc(clear) - acc(vague): positive = the paradigm loses accuracy when the question is vaguer.
Writes report_vague/fragility.csv and report_vague/figures/fragility.png.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config  # noqa: E402

work = Path(load_config()["paths"]["work_dir"])
COMPARISONS = [("Acronym ('CML')", work / "report"), ("Vague name ('leukemia')", work / "report_vague")]
NAMES = {"llm_only": "LLM-only", "naive": "NaiveRAG", "graph": "GraphRAG", "hybrid": "HybridRAG",
         "iterative": "IterativeRAG"}
rows = []
for label, d in COMPARISONS:
    p = d / "rq1_counterfactual_gap.csv"
    if not p.exists():
        print("skip (not run yet):", p)
        continue
    t = pd.read_csv(p)
    t["comparison"] = label
    rows.append(t)
F = pd.concat(rows)
F["halluc_gap"] = F.halluc_vague - F.halluc_clear  # positive = hallucinates MORE when vague
out = work / "report_vague"
(out / "figures").mkdir(parents=True, exist_ok=True)
F.to_csv(out / "fragility.csv", index=False)
cols = ["comparison", "paradigm", "n_pairs", "acc_clear", "acc_vague", "gap", "gap_ci_lo", "gap_ci_hi", "mcnemar_p",
        "halluc_gap"]
print(F[cols].round(3).to_string(index=False))

# ---- figure: accuracy lost per paradigm, one row per paradigm, one marker per comparison, 95% CI whiskers
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(7.2, 3.8))
order = list(NAMES)
for k, (label, color) in enumerate(zip(F.comparison.unique(), [BLUE, ORANGE])):
    t = F[F.comparison == label].set_index("paradigm").loc[order]
    y = [i + (k - 0.5) * 0.28 for i in range(len(order))]
    ax.errorbar(t.gap * 100, y, xerr=[(t.gap - t.gap_ci_lo) * 100, (t.gap_ci_hi - t.gap) * 100], fmt="o",
                color=color, ms=7, capsize=0, elinewidth=2, markeredgecolor="white", label=label)
    for yy, (_, r) in zip(y, t.iterrows()):
        ax.text(r.gap_ci_hi * 100 + 0.8, yy, f"{r.gap * 100:+.1f}{'*' if r.mcnemar_p < 0.05 else ''}",
                va="center", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(range(len(order)), [NAMES[p] for p in order])
ax.invert_yaxis()
ax.grid(axis="x", color=GRID)
ax.set_xlabel("Accuracy lost when the question becomes vaguer (points, 95% CI, * = McNemar p < 0.05)", fontsize=10)
ax.margins(x=0.12)
ax.set_title("Accuracy lost by each paradigm", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.savefig(out / "figures" / "fragility.png")
print("->", out / "fragility.csv", out / "figures" / "fragility.png")
