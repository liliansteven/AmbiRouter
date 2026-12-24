"""Online router service: POST /v1/query -> A(q) -> 4-term utility -> abstain gate -> execute ONE paradigm.

Every request is appended to artifacts/audit_log.jsonl (route, A(q) components, utilities of all paradigms,
abstain reason, tokens, latency) -> auditable decisions. GET /v1/metrics exposes route distribution and mean
A(q) for drift monitoring. Run:  uvicorn ambirouter.service:app --app-dir src --port 8000
"""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

from .ambiguity import AmbiguityAnalyzer
from .common import Embedder, load_config, read_jsonl
from .data import find_acronyms
from .paradigms import Paradigms
from .router import PARADIGMS, ca_rag_complexity

cfg = load_config()
WORK = Path(cfg["paths"]["work_dir"])
REL_P = WORK / "production_router.json"
if not REL_P.exists():
    REL_P = WORK / "router_release_candidate.json"
REL = json.load(open(REL_P))
LEX = json.load(open(WORK / "acronym_lexicon.json", encoding="utf-8"))
CHUNKS = read_jsonl(WORK / "chunks.jsonl")
AN = AmbiguityAnalyzer(CHUNKS, np.load(WORK / "chunk_emb.npy"), LEX)
import pandas as pd  # noqa: E402

_F = pd.read_csv(WORK / "features.csv")
_F = _F[_F["set"].isin(["amb", "amb_cf", "clean"])]  # same reference as s06_features.py: no vague questions
AN.fit_reference(_F.to_dict("records"))
EMB = Embedder.get(cfg["models"]["embedder"])
PAR = Paradigms(WORK, cfg)
STATS = collections.Counter()
A_SUM = [0.0]
app = FastAPI(title="AmbiRouter", version=REL.get("config_sha", "candidate"))


class Query(BaseModel):
    question: str
    query_type: str = "single_hop"   # factual=single_hop | reasoning=multi_hop | summary
    execute: bool = True             # False = route only (dry run)


def decide(question: str, qtype: str) -> dict:
    t0 = time.perf_counter()
    qv = EMB.encode([question])[0]
    acr = find_acronyms(question, LEX)
    f = AN.raw(question, acr, qv)
    A = AN.score(f)
    w = REL["weights"]
    util = {}
    for b in PARADIGMS:
        q = REL["q_hat"].get(f"{qtype}|{b}", REL["q_prior"][b])
        util[b] = (w["quality"] * q - w["latency"] * REL["l_hat"][b] - w["cost"] * REL["c_hat"][b]
                   - w["ambiguity"] * REL["s_b"][b] * A)
    route = max(util, key=util.get)
    reason = None
    if A > REL["tau_a"] and f["top1_sim"] < REL["tau_c"]:
        reason = f"A(q)={A:.2f}>{REL['tau_a']:.2f} and retrieval confidence {f['top1_sim']:.2f}<{REL['tau_c']:.2f}"
        route = "abstain"
    return {"route": route, "A": round(A, 4), "acronyms": acr, "signals": {k: round(v, 4) for k, v in f.items()},
            "utilities": {k: round(v, 4) for k, v in util.items()}, "abstain_reason": reason,
            "carag_c": ca_rag_complexity(question), "gate_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.get("/health")
def health():
    return {"status": "ok", "router_version": REL.get("config_sha", "candidate"), "paradigms": PARADIGMS}


@app.post("/v1/query")
def query(q: Query):
    d = decide(q.question, q.query_type)
    out = {"question": q.question, **d}
    if d["route"] == "abstain":
        lf = [f"{a} = {LEX[a]['long']}?" for a in d["acronyms"]]
        out["answer"] = ("I can't answer this reliably. " +
                         (f"Did you mean: {'; '.join(lf)} Please rephrase with the full term." if lf else
                          "Please add more detail."))
    elif q.execute:
        res = PAR.run(d["route"], q.question)
        out.update(answer=res["answer"], tokens=res["total_tokens"], latency_ms=res["latency_ms"])
    STATS[d["route"]] += 1
    A_SUM[0] += d["A"]
    with open(WORK / "audit_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "router_version": REL.get("config_sha", "candidate"), **out},
                           ensure_ascii=False) + "\n")
    return out


@app.get("/v1/metrics")
def metrics():
    n = sum(STATS.values()) or 1
    return {"requests": sum(STATS.values()), "route_share": {k: v / n for k, v in STATS.items()},
            "mean_A": A_SUM[0] / n}
