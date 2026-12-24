"""Step 9: is the abstain gate better than withholding answers at random?

1. Withholds as many test questions as the gate, chosen at random (20,000 draws), and compares the remaining
   hallucinations and correct answers with those of the gate (one-sided permutation test).
2. Reports how far the development averages of latency and tokens are from the test averages.
3. Draws Fig. 2 of the report.

Run after s07. Writes gate_vs_random.json and latency_token_prediction.csv next to the s07 tables, and
artifacts/report_vague/figures/gate.pdf and gate.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ambirouter.common import read_jsonl  # noqa: E402
from ambirouter.router import ABSTAIN, PARADIGMS  # noqa: E402

N_DRAWS = 20_000
SETTINGS = [  # name, folder with the cached answers, report folder, question sets
    ("Medical acronym", "artifacts", "report", ["amb", "amb_cf", "clean"]),
    ("Medical vague", "artifacts", "report_vague", ["amb", "amb_un", "clean"]),
    ("Legal", "artifacts_legal", "report", ["amb", "amb_cf", "clean"]),
]


def load_answers(folder: Path) -> pd.DataFrame:
    """One row per question and paradigm: the judge's label, latency, tokens, question set, and split."""
    runs = pd.concat([pd.DataFrame(read_jsonl(folder / "runs" / f"{p}.jsonl")) for p in PARADIGMS])
    runs = runs.drop_duplicates(["uid", "paradigm"], keep="last")
    judged = pd.DataFrame(read_jsonl(folder / "judgments.jsonl")).drop_duplicates(["uid", "paradigm"], keep="last")
    feats = pd.read_csv(folder / "features.csv")[["uid", "set", "split"]]
    return runs.merge(judged[["uid", "paradigm", "label"]], on=["uid", "paradigm"]).merge(feats, on="uid")


def gate_vs_random(answers: pd.DataFrame, audit: list[dict], rng: np.random.Generator) -> dict | None:
    label = answers.set_index(["uid", "paradigm"]).label
    question_set = answers.drop_duplicates("uid").set_index("uid")["set"]
    chosen = [max(a["utilities"], key=a["utilities"].get) for a in audit]  # paradigm that would answer without a gate
    labels = np.array([label[a["uid"], b] for a, b in zip(audit, chosen)])
    withheld = np.array([a["route"] == ABSTAIN for a in audit])
    n, k = len(audit), int(withheld.sum())
    if k == 0:
        return None  # calibration kept the gate inactive
    wrong, right = labels == "incorrect", labels == "correct"
    gate_wrong, gate_right = wrong[~withheld].sum(), right[~withheld].sum()
    random_wrong, random_right = np.empty(N_DRAWS), np.empty(N_DRAWS)
    for i in range(N_DRAWS):
        drop = rng.choice(n, k, replace=False)
        random_wrong[i] = wrong.sum() - wrong[drop].sum()
        random_right[i] = right.sum() - right[drop].sum()
    sets = np.array([question_set[a["uid"]] for a in audit])
    return {
        "n": n, "withheld": k, "withheld_pct": round(100 * k / n, 1),
        "gate_hallucinated_pct": round(100 * gate_wrong / n, 1),
        "random_hallucinated_pct": round(100 * random_wrong.mean() / n, 1),
        "p_hallucinated": float((random_wrong <= gate_wrong).mean()),
        "gate_correct_pct": round(100 * gate_right / n, 1),
        "random_correct_pct": round(100 * random_right.mean() / n, 1),
        "p_correct": float((random_right >= gate_right).mean()),
        "withheld_pct_by_set": {s: round(100 * withheld[sets == s].mean(), 1) for s in sorted(set(sets))},
    }


def prediction_error(answers: pd.DataFrame, sets: list[str]) -> pd.DataFrame:
    """Development average relative to the test average, in percent."""
    means = answers[answers.set.isin(sets)].groupby(["split", "paradigm"])[["latency_ms", "total_tokens"]].mean()
    return (100 * (means.loc["dev"] / means.loc["test"] - 1)).round(1)


def draw_gate_figure(report: Path) -> None:
    curve = pd.read_csv(report / "rq3_risk_coverage.csv").sort_values("abstain_rate")
    gate = pd.read_csv(report / "router_comparison_test.csv").set_index("policy").loc["ambi_4term_gate"]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    x, x_max = 100 * curve.abstain_rate, 100 * curve.abstain_rate.max()
    for column, color, name in [("hallucination_rate", "#D9532F", "Hallucinated"), ("correct_rate", "#0B7A75", "Correct")]:
        start, point = 100 * curve[column].iloc[0], (100 * gate.abstain_rate, 100 * gate[column])
        ax.plot(x, 100 * curve[column], color=color, lw=1.8)
        ax.plot([0, x_max], [start, start * (1 - x_max / 100)], color=color, lw=1, ls=(0, (4, 2)))
        ax.plot(*point, "o", color=color, ms=5.5, mec="white", mew=0.8, zorder=5)
        ax.annotate(f"{point[1]:.1f}%", point, textcoords="offset points", xytext=(3, 6), fontsize=8, color=color)
        ax.text(1, start + 1.6, name, color=color, fontsize=8.5, weight="bold")
    ax.plot([], [], color="0.3", lw=1.8, label="Abstain gate")
    ax.plot([], [], color="0.3", lw=1, ls=(0, (4, 2)), label="Random withholding")
    ax.plot([], [], "o", color="0.3", ms=5, label="Calibrated thresholds")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.02, 1.08), handlelength=2.2)
    ax.set(xlim=(0, 63), ylim=(0, 46), xlabel="Questions withheld (%)", ylabel="Share of all questions (%)")
    ax.grid(axis="y", color="0.9", lw=0.6)
    layout = {"bbox_inches": "tight", "pad_inches": 0.02}
    fig.savefig(report / "figures" / "gate.png", dpi=200, **layout)
    fig.savefig(report / "figures" / "gate.pdf", metadata={"CreationDate": None}, **layout)  # same bytes in every run


def main() -> None:
    rng = np.random.default_rng(834)
    for name, folder, report, sets in SETTINGS:
        answers, out = load_answers(ROOT / folder), ROOT / folder / report
        prediction_error(answers, sets).to_csv(out / "latency_token_prediction.csv")
        result = gate_vs_random(answers, read_jsonl(out / "audit_log_test.jsonl"), rng)
        if result is None:
            print(f"{name}: the gate is inactive")
            continue
        json.dump(result, open(out / "gate_vs_random.json", "w"), indent=1)
        print(f"{name}: {json.dumps(result)}")
    draw_gate_figure(ROOT / "artifacts" / "report_vague")


if __name__ == "__main__":
    main()
