"""Step 6: per-query routing features — A(q) components, CA-RAG complexity c(q), query type, gate latency."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.ambiguity import COMPONENTS_V2, AmbiguityAnalyzer  # noqa: E402
from ambirouter.common import Embedder, load_config, read_jsonl  # noqa: E402
from ambirouter.data import find_acronyms  # noqa: E402
from ambirouter.router import ca_rag_complexity  # noqa: E402

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
Q = read_jsonl(work / "queries.jsonl")
chunks = read_jsonl(work / "chunks.jsonl")
lex = json.load(open(work / "acronym_lexicon.json", encoding="utf-8"))
an = AmbiguityAnalyzer(chunks, np.load(work / "chunk_emb.npy"), lex)
emb = Embedder.get(cfg["models"]["embedder"])

emb.encode(["warm-up"])
qv = emb.encode([q["question"] for q in Q], batch_size=64)
t0 = time.perf_counter()  # realistic online latency: one query at a time
for q in Q[:100]:
    emb.encode([q["question"]])
embed_ms = (time.perf_counter() - t0) * 1000 / 100

rows = []
t0 = time.perf_counter()
for q, v in zip(Q, qv):
    acr = find_acronyms(q["question"], lex)  # recomputed from the ACTUAL text (cf twins have none)
    rows.append({"uid": q["uid"], **an.raw(q["question"], acr, v)})
analyze_ms = (time.perf_counter() - t0) * 1000 / len(Q)
# percentile reference = the non-vague questions only, so adding the vague questions never changes A(q)
REF_SETS = {"amb", "amb_cf", "clean"}
an.fit_reference([r for r, q in zip(rows, Q) if q["set"] in REF_SETS])
for r in rows:
    r["A"] = an.score(r)                    # acronym settings: every signal except family size
    r["A2"] = an.score(r, COMPONENTS_V2)    # vague setting: with family size (lex_head)

df = pd.DataFrame(rows)
meta = pd.DataFrame([{"uid": q["uid"], "qid": q["qid"], "set": q["set"], "split": q["split"], "type": q["type"],
                      "n_words": len(q["question"].split()), "carag_c": ca_rag_complexity(q["question"])}
                     for q in Q])
df = meta.merge(df, on="uid")
df["carag_bucket"] = pd.cut(df["carag_c"], [-0.01, 0.33, 0.66, 1.01], labels=["low", "mid", "high"]).astype(str)
df.to_csv(work / "features.csv", index=False)
gate_ms = embed_ms + analyze_ms
json.dump({"gate_ms_per_query": gate_ms, "embed_ms": embed_ms, "analyze_ms": analyze_ms},
          open(work / "gate_latency.json", "w"), indent=1)
print(df.groupby("set")[["A", "A2"] + COMPONENTS_V2].mean().round(3).T)
print(f"ambiguity gate overhead: {gate_ms:.1f} ms/query (embed {embed_ms:.1f} + analyze {analyze_ms:.1f})")
