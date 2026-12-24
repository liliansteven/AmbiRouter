"""Utility routers, baselines and the abstention gate.

All routers share ONE utility engine; they differ only in the signal used to estimate quality:

  U(b|q) = wQ·Q̂(b|q) − wL·L̂_b − wC·Ĉ_b − wA·s_b·A(q)

  Q̂(b|q)  dev-split accuracy of paradigm b in the query's signal bucket
  L̂_b,Ĉ_b dev-split mean latency / total tokens of b, normalised to [0,1] over the catalogue
  s_b     ambiguity SENSITIVITY of b: accuracy it loses on matched dev questions that become ambiguous, in [0,1]
  A(q)    query ambiguity score (ambiguity.py)

Fixing s_b from data (not by hand) is what makes the 4th term a measured risk, not a hard-coded rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PARADIGMS = ["llm_only", "naive", "graph", "hybrid", "iterative"]
ABSTAIN = "abstain"


# ------------------------------------------------------------------ CA-RAG complexity heuristic
CUES = ("how", "why", "compare", "difference", "explain", "relationship", "impact", "and", "versus")


def ca_rag_complexity(q: str, alpha=0.6, beta=0.4, lmax=20, kmax=3) -> float:
    """c(q) from CA-RAG (Mishra 2026): word length + interrogative cue words, clipped to [0,1]."""
    w = q.lower().split()
    cues = sum(1 for t in w if t.strip("?,.") in CUES)
    return float(np.clip(alpha * len(w) / lmax + beta * cues / kmax, 0, 1))


# ------------------------------------------------------------------ fitted router state
@dataclass
class UtilityRouter:
    name: str
    signal: str                         # column used to bucket Q̂: "none" | "type" | "carag_bucket"
    weights: dict
    use_ambiguity: bool = False
    abstain: bool = False
    q_hat: dict = field(default_factory=dict)       # (bucket, paradigm) -> acc
    l_hat: dict = field(default_factory=dict)
    c_hat: dict = field(default_factory=dict)
    s_b: dict = field(default_factory=dict)
    tau_a: float = 1.1
    tau_c: float = -1.0
    pair: tuple = ("amb_cf", "amb")     # (clear, vague) sets used to MEASURE s_b; vague setting: ("amb", "amb_un")
    a_col: str = "A"                    # ambiguity score: "A", or "A2" in the vague setting

    # ---------------- fit on dev
    def fit(self, dev: pd.DataFrame, feats: pd.DataFrame):
        extra = [c for c in feats.columns if c not in dev.columns or c == "uid"]
        d = dev.merge(feats[extra], on="uid")
        d["bucket"] = d[self.signal] if self.signal != "none" else "all"
        self.q_hat = d.groupby(["bucket", "paradigm"])["correct"].mean().to_dict()
        self.q_prior = d.groupby("paradigm")["correct"].mean().to_dict()
        lat = d.groupby("paradigm")["latency_ms"].mean()
        tok = d.groupby("paradigm")["total_tokens"].mean()
        self.l_hat = (lat / lat.max()).to_dict()
        self.c_hat = (tok / tok.max()).to_dict()
        # ambiguity sensitivity from COUNTERFACTUAL PAIRS on dev (causal: same query, acronym vs expanded)
        #   drop_b = acc_b(amb_cf) - acc_b(amb); fall back to high-A vs low-A split if no pairs.
        clear, vague = self.pair
        if {clear, vague} <= set(d["set"]):
            cf = d[d.set == clear].groupby("paradigm")["correct"].mean()
            am = d[d.set == vague].groupby("paradigm")["correct"].mean()
            drop = {b: max(0.0, cf.get(b, 0) - am.get(b, 0)) for b in PARADIGMS}
        else:
            med = d.drop_duplicates("uid")[self.a_col].median()
            hi, lo = d[d[self.a_col] > med], d[d[self.a_col] <= med]
            drop = {b: max(0.0, lo[lo.paradigm == b]["correct"].mean() - hi[hi.paradigm == b]["correct"].mean())
                    for b in PARADIGMS}
        mx = max(drop.values()) or 1.0
        self.s_b = {b: v / mx for b, v in drop.items()}
        self.raw_drop = drop
        return self

    def utilities(self, row) -> dict:
        w = self.weights
        bucket = row[self.signal] if self.signal != "none" else "all"
        u = {}
        for b in PARADIGMS:
            q = self.q_hat.get((bucket, b), self.q_prior.get(b, 0.0))
            v = w["quality"] * q - w["latency"] * self.l_hat[b] - w["cost"] * self.c_hat[b]
            if self.use_ambiguity:
                v -= w["ambiguity"] * self.s_b[b] * row[self.a_col]
            u[b] = v
        return u

    def route(self, row) -> tuple[str, dict]:
        u = self.utilities(row)
        best = max(u, key=u.get)
        if self.abstain and row[self.a_col] > self.tau_a and row["top1_sim"] < self.tau_c:
            return ABSTAIN, u
        return best, u


# ------------------------------------------------------------------ abstention calibration
def calibrate_abstention(router: UtilityRouter, dev_tab: pd.DataFrame, feats: pd.DataFrame,
                         halluc_cost=1.0):
    """Grid-search (tau_A, tau_conf) on dev maximising  #correct − halluc_cost·#incorrect.
    Abstaining scores 0, so the gate only fires where expected hallucination outweighs expected gain."""
    f = feats.set_index("uid")
    piv_c = dev_tab.pivot(index="uid", columns="paradigm", values="correct")
    piv_h = dev_tab.pivot(index="uid", columns="paradigm", values="hallucinated")
    router.abstain = False
    choice = {uid: router.route(f.loc[uid])[0] for uid in piv_c.index}
    gain = np.array([piv_c.loc[u, b] - halluc_cost * piv_h.loc[u, b] for u, b in choice.items()])
    A = f.loc[piv_c.index, router.a_col].to_numpy()
    C = f.loc[piv_c.index, "top1_sim"].to_numpy()
    best = (gain.sum(), 1.1, -1.0)
    for ta in np.quantile(A, np.linspace(0.3, 0.95, 14)):
        for tc in np.quantile(C, np.linspace(0.05, 0.7, 14)):
            mask = (A > ta) & (C < tc)
            score = gain[~mask].sum()
            if score > best[0] + 1e-9:
                best = (score, float(ta), float(tc))
    router.abstain, router.tau_a, router.tau_c = True, best[1], best[2]
    return router


# ------------------------------------------------------------------ evaluation
def evaluate_policy(choices: dict, tab: pd.DataFrame, feats: pd.DataFrame, gate_ms: float = 0.0) -> dict:
    """choices: uid -> paradigm | 'abstain'. Abstain = no generation (0 gen tokens; gate cost only)."""
    t = tab.set_index(["uid", "paradigm"])
    n = len(choices)
    corr = hal = abst = 0
    tokens, lat = [], []
    for uid, b in choices.items():
        if b == ABSTAIN:
            abst += 1
            tokens.append(0); lat.append(gate_ms)
            continue
        r = t.loc[(uid, b)]
        corr += r["correct"]; hal += r["hallucinated"]
        tokens.append(r["total_tokens"]); lat.append(r["latency_ms"] + gate_ms)
    answered = n - abst
    return {"n": n, "correct_rate": corr / n, "hallucination_rate": hal / n, "abstain_rate": abst / n,
            "selective_acc": corr / answered if answered else float("nan"),
            "mean_tokens": float(np.mean(tokens)), "mean_latency_ms": float(np.mean(lat))}


def oracle_choices(tab: pd.DataFrame) -> dict:
    """Cheapest correct paradigm; abstain if none is correct (RRB 'cannot answer' label)."""
    out = {}
    for uid, g in tab.groupby("uid"):
        ok = g[g.correct == 1]
        out[uid] = ok.sort_values("total_tokens").iloc[0]["paradigm"] if len(ok) else ABSTAIN
    return out
