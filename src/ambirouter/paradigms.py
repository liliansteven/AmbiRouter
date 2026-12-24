"""Local re-implementation of the five RAGRouter-Bench paradigms.

Design follows RAGRouter-Bench (RAGCore/Retriever/*): NaiveRetriever (dense top-K, sim>=0.4, token budget),
GraphRetriever (LLM query-entity extraction -> seed entities by embedding -> Personalized PageRank ->
triplets -> source chunks), HybridRAG (interleave naive + graph sources), IterativeRAG (round-0 direct
answer, then up to 3 retrieve->generate->evaluate rounds with graph retriever), LLM-only.
Every paradigm returns the answer plus full telemetry (tokens, latency, retrieval confidence).
"""
from __future__ import annotations

import pickle
import time
from collections import defaultdict
from pathlib import Path

import faiss
import networkx as nx
import numpy as np

from . import prompts as P
from .common import LLM, Embedder, Usage, est_tokens, parse_json, read_jsonl

REFUSAL = "I cannot answer"


def is_refusal(ans: str) -> bool:
    return (not ans) or ans.strip().lower().startswith("i cannot answer")


def budget(chunks: list[dict], tok_budget: int) -> list[dict]:
    out, tot = [], 0
    for c in chunks:
        t = est_tokens(c["text"])
        if tot + t > tok_budget:
            break
        out.append(c)
        tot += t
    return out


# =========================================================================== retrievers
class NaiveRetriever:
    def __init__(self, work: Path, cfg: dict):
        self.cfg = cfg
        self.chunks = read_jsonl(work / "chunks.jsonl")
        self.emb = np.load(work / "chunk_emb.npy")
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.embedder = Embedder.get(cfg["models"]["embedder"])

    def search_vec(self, qv: np.ndarray, k: int):
        s, i = self.index.search(qv.reshape(1, -1), k)
        return s[0], i[0]

    def retrieve(self, query: str) -> tuple[list[dict], dict]:
        r = self.cfg["retrieval"]
        t0 = time.perf_counter()
        qv = self.embedder.encode([query])[0]
        sims, ids = self.search_vec(qv, r["top_k"])
        hits = [{**self.chunks[i], "sim": float(s)} for s, i in zip(sims, ids) if s >= r["min_sim"]]
        hits = budget(hits, r["context_token_budget"])
        info = {"retrieval_ms": (time.perf_counter() - t0) * 1000,
                "confidence": float(sims[0]) if len(sims) else 0.0, "n_ctx": len(hits)}
        return hits, info


class GraphRetriever:
    def __init__(self, work: Path, cfg: dict, llm: LLM):
        self.cfg, self.llm = cfg, llm
        self.chunks = read_jsonl(work / "chunks.jsonl")
        with open(work / "graph.pkl", "rb") as f:
            g = pickle.load(f)
        self.G: nx.Graph = g["G"]
        self.entities: list[str] = g["entities"]
        self.ent_emb = np.load(work / "entity_emb.npy")
        self.ent_index = faiss.IndexFlatIP(self.ent_emb.shape[1])
        self.ent_index.add(self.ent_emb)
        self.embedder = Embedder.get(cfg["models"]["embedder"])

    def query_entities(self, query: str) -> tuple[list[str], Usage]:
        txt, u = self.llm.chat([{"role": "system", "content": P.ENTITY_SYSTEM},
                                {"role": "user", "content": f"Text: {query}"}], temperature=0.0,
                               max_tokens=150)
        ents = parse_json(txt, [])
        ents = [e for e in ents if isinstance(e, str) and e.strip()] if isinstance(ents, list) else []
        return (ents or [query]), u

    def retrieve(self, query: str) -> tuple[list[dict], dict, Usage]:
        r = self.cfg["retrieval"]
        ents, u = self.query_entities(query)
        t1 = time.perf_counter()
        ev = self.embedder.encode(ents)
        sims, ids = self.ent_index.search(ev, r["graph_seed_entities"])
        seeds: dict[int, float] = {}
        for srow, irow in zip(sims, ids):
            for s, i in zip(srow, irow):
                if s >= r["graph_entity_min_sim"]:
                    seeds[int(i)] = max(seeds.get(int(i), 0.0), float(s))
        seeds = dict(sorted(seeds.items(), key=lambda x: -x[1])[: r["graph_seed_entities"]])
        info = {"confidence": max(seeds.values()) if seeds else 0.0, "n_seeds": len(seeds)}
        if not seeds:
            info.update(retrieval_ms=(time.perf_counter() - t1) * 1000, n_ctx=0)
            return [], info, u
        names = {i: self.entities[i] for i in seeds}
        pers = {names[i]: s for i, s in seeds.items() if names[i] in self.G}
        if not pers:
            info.update(retrieval_ms=(time.perf_counter() - t1) * 1000, n_ctx=0)
            return [], info, u
        ppr = nx.pagerank(self.G, alpha=r["ppr_alpha"], personalization=pers, max_iter=100,
                          weight="weight")
        top = dict(sorted(ppr.items(), key=lambda x: -x[1])[: r["ppr_max_nodes"]])
        # score source chunks of triplets inside the PPR subgraph (RRB: collect_source_sentences)
        chunk_score: dict[int, float] = defaultdict(float)
        for a, b, d in self.G.subgraph(top.keys()).edges(data=True):
            for cid in d["chunks"]:
                chunk_score[cid] += top[a] + top[b]
        ranked = sorted(chunk_score.items(), key=lambda x: -x[1])
        hits = budget([{**self.chunks[c], "sim": float(s)} for c, s in ranked],
                      r["context_token_budget"])
        info.update(retrieval_ms=(time.perf_counter() - t1) * 1000, n_ctx=len(hits))
        return hits, info, u


# =========================================================================== paradigms
class Paradigms:
    def __init__(self, work: Path, cfg: dict):
        self.cfg = cfg
        m = cfg["models"]
        self.llm = LLM(m["generator"], m["ollama_url"], m["num_ctx"])
        self.naive = NaiveRetriever(work, cfg)
        self.graph = GraphRetriever(work, cfg, self.llm) if (work / "graph.pkl").exists() else None
        r = cfg["retrieval"]
        self.gen_kw = {"temperature": r["temperature"], "max_tokens": r["max_tokens"]}

    # -- generation helpers
    def _direct(self, q):
        return self.llm.chat([{"role": "system", "content": P.QA_SYSTEM},
                              {"role": "user", "content": f"Question: {q}"}], **self.gen_kw)

    def _rag(self, q, chunks):
        ctx = "\n\n".join(c["text"] for c in chunks)
        return self.llm.chat([{"role": "system", "content": P.RAG_SYSTEM},
                              {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}\n\nAnswer:"}],
                             **self.gen_kw)

    def _evaluate(self, q, a, ctx="None"):
        txt, u = self.llm.chat([{"role": "system", "content": P.ITERATIVE_EVAL_SYSTEM},
                                {"role": "user", "content": f"Question: {q}\n\nAnswer: {a}\n\nContext: {ctx}"}],
                               temperature=0.1, max_tokens=200, json_mode=True)
        d = parse_json(txt, {})
        return (d if isinstance(d, dict) else {}), u

    # -- the five paradigms
    def llm_only(self, q):
        a, u = self._direct(q)
        return {"answer": a, "confidence": None, "retrieval_ms": 0.0, "n_ctx": 0, "chunk_ids": []}, u

    def naive_rag(self, q):
        hits, info = self.naive.retrieve(q)
        a, u = self._rag(q, hits)
        return {"answer": a, **info, "chunk_ids": [h["chunk_id"] for h in hits]}, u

    def graph_rag(self, q):
        hits, info, u0 = self.graph.retrieve(q)
        a, u = self._rag(q, hits) if hits else (REFUSAL, Usage())
        return {"answer": a, **info, "chunk_ids": [h["chunk_id"] for h in hits]}, u0.add(u)

    def hybrid_rag(self, q):
        nh, ni = self.naive.retrieve(q)
        gh, gi, u0 = self.graph.retrieve(q)
        seen, merged = set(), []
        for pair in zip(nh + [None] * len(gh), gh + [None] * len(nh)):  # interleave (RRB merge_interleave)
            for c in pair:
                if c is not None and c["chunk_id"] not in seen:
                    seen.add(c["chunk_id"])
                    merged.append(c)
        merged = budget(merged, self.cfg["retrieval"]["context_token_budget"])
        a, u = self._rag(q, merged)
        info = {"retrieval_ms": ni["retrieval_ms"] + gi["retrieval_ms"],
                "confidence": max(ni["confidence"], gi["confidence"]), "n_ctx": len(merged)}
        return {"answer": a, **info, "chunk_ids": [h["chunk_id"] for h in merged]}, u0.add(u)

    def iterative_rag(self, q):
        r = self.cfg["retrieval"]
        usage = Usage()
        a, u = self._direct(q); usage.add(u)
        ev, u = self._evaluate(q, a); usage.add(u)
        rounds, ret_ms, conf, chunks, queries = 0, 0.0, None, [], [q]
        if not ev.get("sufficient", False):
            cur = ev.get("sub_question") or q
            if cur in queries:
                cur = q
            queries.append(cur)
            for it in range(1, r["iterative_max_rounds"] + 1):
                rounds = it
                hits, info, u = self.graph.retrieve(cur); usage.add(u)
                ret_ms += info["retrieval_ms"]
                conf = info["confidence"] if conf is None else max(conf, info["confidence"])
                ids = {c["chunk_id"] for c in chunks}
                chunks += [h for h in hits if h["chunk_id"] not in ids]
                ctx_chunks = budget(chunks, r["context_token_budget"])
                a, u = self._rag(q, ctx_chunks); usage.add(u)
                ctx = "\n\n".join(c["text"] for c in ctx_chunks)[:2000]
                ev, u = self._evaluate(q, a, ctx); usage.add(u)
                if ev.get("sufficient", False):
                    break
                sub = ev.get("sub_question")
                if not sub or sub in queries:
                    break
                queries.append(sub)
                cur = sub
        return {"answer": a, "confidence": conf, "retrieval_ms": ret_ms, "n_ctx": len(chunks),
                "rounds": rounds, "chunk_ids": [c["chunk_id"] for c in chunks][:50]}, usage

    def run(self, name: str, q: str) -> dict:
        fn = {"llm_only": self.llm_only, "naive": self.naive_rag, "graph": self.graph_rag,
              "hybrid": self.hybrid_rag, "iterative": self.iterative_rag}[name]
        t0 = time.perf_counter()
        out, usage = fn(q)
        out.update(usage.as_dict())
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["refused"] = is_refusal(out["answer"])
        return out


# =========================================================================== graph build
def triplet_messages(text: str):
    return [{"role": "system", "content": P.TRIPLET_SYSTEM}, {"role": "user", "content": f"Text: {text}"}]


def build_graph(triplets_by_chunk: dict[int, list]) -> tuple[nx.Graph, list[str]]:
    G = nx.Graph()
    for cid, trips in triplets_by_chunk.items():
        for t in trips:
            if not (isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) for x in t)):
                continue
            s, rel, o = (x.strip() for x in t)
            if not s or not o or s.lower() == o.lower():
                continue
            if G.has_edge(s, o):
                G[s][o]["weight"] += 1
                G[s][o]["chunks"].add(cid)
                G[s][o]["rels"].add(rel)
            else:
                G.add_edge(s, o, weight=1, chunks={cid}, rels={rel})
    return G, list(G.nodes())
