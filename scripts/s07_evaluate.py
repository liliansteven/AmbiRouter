"""Step 7: fit routers on dev, evaluate on test, answer RQ1–RQ3, log to MLflow, write the result tables and the router release file."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.ambiguity import COMPONENTS, COMPONENTS_V2  # noqa: E402
from ambirouter.common import load_config, read_jsonl  # noqa: E402
from ambirouter.router import (ABSTAIN, PARADIGMS, UtilityRouter, calibrate_abstention,  # noqa: E402
                               evaluate_policy, oracle_choices)

warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn 1.10 renames C, older versions need it

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
ap.add_argument("--no-mlflow", action="store_true")
ap.add_argument("--sets", nargs="+", default=["amb", "amb_cf", "clean"], help="question sets to evaluate")
ap.add_argument("--pair", nargs=2, default=["amb_cf", "amb"], metavar=("CLEAR", "VAGUE"),
                help="matched sets for RQ1 and s_b (acronym setting: amb_cf amb; vague setting: amb amb_un)")
ap.add_argument("--a-col", default="A", choices=["A", "A2"], help="ambiguity score version")
ap.add_argument("--report-dir", default="report")
ap.add_argument("--tag", default="evaluate", help="MLflow run name")
args = ap.parse_args()
cfg = load_config(args.config)
work = Path(cfg["paths"]["work_dir"])
rep = work / args.report_dir
rep.mkdir(exist_ok=True)
CLEAR, VAGUE = args.pair
ACOL = args.a_col
COMPS = COMPONENTS_V2 if ACOL == "A2" else COMPONENTS
print(f"[{args.tag}] sets={args.sets} pair clear={CLEAR} vague={VAGUE} score={ACOL} -> {rep}")

# ------------------------------------------------------------------ assemble (query × paradigm) table
runs = pd.concat([pd.DataFrame(read_jsonl(work / "runs" / f"{p}.jsonl")) for p in PARADIGMS])
jud = pd.DataFrame(read_jsonl(work / "judgments.jsonl")).drop_duplicates(["uid", "paradigm"], keep="last")
tab = runs.drop_duplicates(["uid", "paradigm"], keep="last").merge(jud, on=["uid", "paradigm"])
tab["correct"] = (tab.label == "correct").astype(int)
tab["hallucinated"] = (tab.label == "incorrect").astype(int)
complete = tab.groupby("uid").paradigm.nunique()
tab = tab[tab.uid.isin(complete[complete == len(PARADIGMS)].index)]
feats = pd.read_csv(work / "features.csv")
feats = feats[feats.uid.isin(tab.uid.unique()) & feats.set.isin(args.sets)]
tab = tab[tab.uid.isin(feats.uid)]
tab = tab.merge(feats[["uid", "set", "split", "type", "qid"]], on="uid")
gate_ms = json.load(open(work / "gate_latency.json"))["gate_ms_per_query"]
dev, test = tab[tab.split == "dev"], tab[tab.split == "test"]
fdev, ftest = feats[feats.split == "dev"], feats[feats.split == "test"]
print(f"complete queries: dev={dev.uid.nunique()} test={test.uid.nunique()}")
results = {}

# ------------------------------------------------------------------ RQ1: does ambiguity hurt, per paradigm?
pair_rows = []
for p in PARADIGMS:
    t = tab[tab.paradigm == p]
    a = t[t.set == VAGUE].set_index("qid")["correct"]
    c = t[t.set == CLEAR].set_index("qid")["correct"]
    common = a.index.intersection(c.index)
    a, c = a.loc[common], c.loc[common]
    rng = np.random.default_rng(0)
    diffs = [(c.values[i] - a.values[i]).mean() for i in [rng.integers(0, len(a), len(a)) for _ in range(2000)]]
    b01, b10 = int(((a == 0) & (c == 1)).sum()), int(((a == 1) & (c == 0)).sum())
    from scipy.stats import binomtest
    pval = binomtest(b01, b01 + b10).pvalue if b01 + b10 else 1.0
    # hallucination rates on the same matched questions as the accuracies above
    h = [t[t.set == s].set_index("qid")["hallucinated"].loc[common].mean() for s in (VAGUE, CLEAR)]
    pair_rows.append({"paradigm": p, "n_pairs": len(common), "acc_vague": a.mean(), "acc_clear": c.mean(),
                      "gap": c.mean() - a.mean(), "gap_ci_lo": np.percentile(diffs, 2.5),
                      "gap_ci_hi": np.percentile(diffs, 97.5), "mcnemar_p": pval,
                      "halluc_vague": h[0], "halluc_clear": h[1],
                      "acc_clean": t[t.set == "clean"]["correct"].mean()})
rq1 = pd.DataFrame(pair_rows)
rq1.to_csv(rep / "rq1_counterfactual_gap.csv", index=False)
print(f"\nRQ1  counterfactual pairs (vague={VAGUE} vs clear={CLEAR}), all splits\n", rq1.round(3).to_string(index=False))

# does A(q) predict failure? (AUC of each component vs. naive failure, original queries only)
from sklearn.metrics import roc_auc_score  # noqa: E402
fail = tab[(tab.paradigm == "naive") & (tab.set != "amb_cf")][["uid", "correct"]].merge(feats, on="uid")
sig_cols = COMPONENTS_V2 + ["A", "A2", "carag_c"]
auc = {c: roc_auc_score(1 - fail.correct, fail[c]) for c in sig_cols}
pd.Series(auc).to_csv(rep / "rq1_signal_auc_naive_failure.csv")
print("\nAUC of signal -> NaiveRAG failure:", {k: round(v, 3) for k, v in auc.items()})
# does the signal NOTICE the vague twin? (AUC vague-vs-clear, before any generation)
vc = feats[feats.set.isin([CLEAR, VAGUE])]
auc_vc = {c: roc_auc_score((vc.set == VAGUE).astype(int), vc[c]) for c in sig_cols}
pd.Series(auc_vc).to_csv(rep / "rq1_signal_auc_vague_vs_clear.csv")
print("AUC of signal -> vague vs clear twin:", {k: round(v, 3) for k, v in auc_vc.items()})

# ------------------------------------------------------------------ routers
W = cfg["router"]["weights"]
KW = {"pair": (CLEAR, VAGUE), "a_col": ACOL}
routers = {
    "carag_3term": UtilityRouter("CA-RAG signal c(q), 3-term", "carag_bucket", W, **KW).fit(dev, fdev),
    "utility_3term": UtilityRouter("Type-aware 3-term (ambiguity-blind)", "type", W, **KW).fit(dev, fdev),
    "ambi_4term": UtilityRouter("Ambiguity-aware 4-term", "type", W, use_ambiguity=True, **KW).fit(dev, fdev),
}
routers["ambi_4term_gate"] = calibrate_abstention(
    UtilityRouter("Ambiguity-aware 4-term + abstain gate", "type", W, use_ambiguity=True, **KW).fit(dev, fdev),
    dev, fdev)
print("\nmeasured ambiguity sensitivity s_b:", {k: round(v, 3) for k, v in routers["ambi_4term"].s_b.items()},
      "\nraw dev accuracy drop:", {k: round(v, 3) for k, v in routers["ambi_4term"].raw_drop.items()},
      f"\ngate thresholds: tau_A={routers['ambi_4term_gate'].tau_a:.3f} tau_conf={routers['ambi_4term_gate'].tau_c:.3f}")

ft = ftest.set_index("uid")
policies = {f"fixed_{p}": {u: p for u in ft.index} for p in PARADIGMS}
rng = np.random.default_rng(834)
policies["random"] = {u: PARADIGMS[i] for u, i in zip(ft.index, rng.integers(0, 5, len(ft)))}
policies["oracle"] = oracle_choices(test)
audit = []
for key, r in routers.items():
    ch = {}
    for u, row in ft.iterrows():
        b, util = r.route(row)
        ch[u] = b
        if key == "ambi_4term_gate":
            audit.append({"uid": u, "route": b, "A": round(row[ACOL], 4), "top1_sim": round(row["top1_sim"], 4),
                          "utilities": {k: round(v, 4) for k, v in util.items()}})
    policies[key] = ch
ar_p = work / "adaptive_rag" / "predictions.json"
if ar_p.exists():
    ar = json.load(open(ar_p))
    policies["adaptive_rag"] = {u: ar[u]["paradigm"] for u in ft.index}

# learned routers (RRB-style): per-paradigm logistic regression, with vs. without ambiguity features
from sklearn.linear_model import LogisticRegression  # noqa: E402


def learned(feat_cols, lam=0.15):
    X = pd.get_dummies(feats.set_index("uid")[feat_cols], columns=["type"]).astype(float)
    cost = routers["utility_3term"].c_hat
    probs = {}
    for p in PARADIGMS:
        d = dev[dev.paradigm == p].set_index("uid")
        m = LogisticRegression(max_iter=2000, C=1.0).fit(X.loc[d.index], d.correct)
        probs[p] = m.predict_proba(X.loc[ft.index])[:, 1]
    sc = np.stack([probs[p] - lam * cost[p] for p in PARADIGMS], 1)
    return {u: PARADIGMS[i] for u, i in zip(ft.index, sc.argmax(1))}


policies["learned_noA"] = learned(["type", "carag_c", "n_words"])
policies["learned_withA"] = learned(["type", "carag_c", "n_words", ACOL] + COMPS)

gate_cost = {k: (gate_ms if k.startswith("ambi") or k == "learned_withA" else 0.0) for k in policies}
summary = []
for k, ch in policies.items():
    row = {"policy": k, **evaluate_policy(ch, test, ftest, gate_cost[k])}
    for s in args.sets:
        sub = {u: b for u, b in ch.items() if ft.loc[u, "set"] == s}
        e = evaluate_policy(sub, test, ftest, gate_cost[k])
        row[f"correct_{s}"], row[f"halluc_{s}"] = e["correct_rate"], e["hallucination_rate"]
    row["route_dist"] = json.dumps(pd.Series(ch).value_counts(normalize=True).round(3).to_dict())
    summary.append(row)
S = pd.DataFrame(summary)
S.to_csv(rep / "router_comparison_test.csv", index=False)
cols = ["policy", "correct_rate", "hallucination_rate", "abstain_rate", "selective_acc", "mean_tokens",
        "mean_latency_ms"] + [f"correct_{s}" for s in args.sets] + [f"halluc_{VAGUE}"]
print("\nROUTER COMPARISON (test split)\n", S[cols].round(3).to_string(index=False))

# paired bootstrap: ambi_4term vs utility_3term (correctness on test)
t_idx = test.set_index(["uid", "paradigm"])


def per_query(ch):
    return np.array([0 if b == ABSTAIN else t_idx.loc[(u, b), "correct"] for u, b in ch.items()])


def boot(a, b, n=5000):
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


uids = list(ft.index)
comp = {}
for other in ["utility_3term", "carag_3term", "adaptive_rag", "fixed_hybrid", "fixed_naive", "learned_noA"]:
    if other in policies:
        comp[f"ambi_4term - {other}"] = boot(per_query({u: policies["ambi_4term"][u] for u in uids}),
                                             per_query({u: policies[other][u] for u in uids}))
# does the gate trade correct answers for fewer hallucinations? (Δhallucination, negative = better)
def per_query_h(ch):
    return np.array([0 if b == ABSTAIN else t_idx.loc[(u, b), "hallucinated"] for u, b in ch.items()])


comp["HALLUC gate - no gate"] = boot(per_query_h({u: policies["ambi_4term_gate"][u] for u in uids}),
                                     per_query_h({u: policies["ambi_4term"][u] for u in uids}))
json.dump(comp, open(rep / "bootstrap_ci.json", "w"), indent=1)
print("\npaired bootstrap Δcorrect (mean, 95% CI):", {k: tuple(round(x, 3) for x in v) for k, v in comp.items()})

# RQ2: disagreement with Adaptive-RAG on short ambiguous queries
short_amb = [u for u in uids if ft.loc[u, "set"] == VAGUE and ft.loc[u, "n_words"] <= 12]
if "adaptive_rag" in policies and short_amb:  # Legal has no short acronym questions
    agree = np.mean([policies["adaptive_rag"][u] == policies["ambi_4term"][u] for u in short_amb])
    dist = {k: pd.Series([policies[k][u] for u in short_amb]).value_counts(normalize=True).round(3).to_dict()
            for k in ["adaptive_rag", "utility_3term", "ambi_4term", "ambi_4term_gate", "oracle"]}
    json.dump({"n": len(short_amb), "agreement_adaptive_vs_ambi": agree, "route_dist": dist},
              open(rep / "rq2_disagreement.json", "w"), indent=1)
    print(f"\nRQ2 short ambiguous queries (n={len(short_amb)}): agreement Adaptive-RAG vs ours = {agree:.2f}")
    for k, v in dist.items():
        print(f"   {k:16s} {v}")

# RQ3: risk–coverage curve of the gate (sweep tau_conf at calibrated tau_A) + overhead
g = routers["ambi_4term_gate"]
curve = []
base_ch = policies["ambi_4term"]
for tc in np.quantile(ft["top1_sim"], np.linspace(0, 0.9, 19)):
    ch = {u: (ABSTAIN if (ft.loc[u, ACOL] > g.tau_a and ft.loc[u, "top1_sim"] < tc) else base_ch[u]) for u in uids}
    e = evaluate_policy(ch, test, ftest, gate_ms)
    curve.append({"tau_conf": tc, "coverage": 1 - e["abstain_rate"], **e})
pd.DataFrame(curve).to_csv(rep / "rq3_risk_coverage.csv", index=False)
mean_lat = S.set_index("policy").loc["ambi_4term", "mean_latency_ms"]
print(f"\nRQ3 gate overhead {gate_ms:.1f} ms/query = {100 * gate_ms / mean_lat:.2f}% of routed mean latency")

# weight sweep (operator steerability): w_A from 0 -> 2
sweep = []
for wa in [0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0]:
    r = UtilityRouter("sweep", "type", {**W, "ambiguity": wa}, use_ambiguity=True, **KW).fit(dev, fdev)
    ch = {u: r.route(row)[0] for u, row in ft.iterrows()}
    sweep.append({"w_A": wa, **evaluate_policy(ch, test, ftest, gate_ms),
                  "share_naive": np.mean([b == "naive" for b in ch.values()])})
pd.DataFrame(sweep).to_csv(rep / "weight_sweep.csv", index=False)

# ------------------------------------------------------------------ release artifact + audit log
release = {"weights": W, "q_hat": {f"{k[0]}|{k[1]}": v for k, v in g.q_hat.items()}, "q_prior": g.q_prior,
           "l_hat": g.l_hat, "c_hat": g.c_hat, "s_b": g.s_b, "tau_a": g.tau_a, "tau_c": g.tau_c,
           "test_metrics": S.set_index("policy").loc["ambi_4term_gate", cols[1:]].to_dict()}
release_p = work / "router_release_candidate.json" if args.report_dir == "report" else rep / "router_release_candidate.json"
json.dump(release, open(release_p, "w"), indent=1)
with open(rep / "audit_log_test.jsonl", "w") as f:
    for a in audit:
        f.write(json.dumps(a) + "\n")

if not args.no_mlflow:
    import mlflow
    _root = Path(__file__).resolve().parents[1]
    mlflow.set_tracking_uri("sqlite:///" + (_root / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name("ambirouter") is None:
        mlflow.create_experiment("ambirouter", artifact_location=(_root / "mlruns").as_uri())
    mlflow.set_experiment("ambirouter")
    with mlflow.start_run(run_name=args.tag):
        mlflow.set_tags({"sets": " ".join(args.sets), "pair": f"{CLEAR}>{VAGUE}", "a_col": ACOL,
                         "corpus": Path(cfg["paths"]["raw_dir"]).name})
        mlflow.log_params({f"w_{k}": v for k, v in W.items()} | {"generator": cfg["models"]["generator"],
                          "judge": cfg["models"]["judge"], "embedder": cfg["models"]["embedder"],
                          "ctx_budget": cfg["retrieval"]["context_token_budget"]})
        for _, r in S.iterrows():
            for m in ["correct_rate", "hallucination_rate", "mean_tokens", "mean_latency_ms", "abstain_rate"]:
                mlflow.log_metric(f"{r.policy}.{m}", float(r[m]))
        mlflow.log_artifacts(str(rep))
        mlflow.log_artifact(str(release_p))
print("\nreport written to", rep)
