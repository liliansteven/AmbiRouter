"""Query-level ambiguity signal A(q) — computed pre-generation from ONE embedding + ONE vector search.

RAGRouter-Bench measures hubness and dispersion once per CORPUS, post hoc. We localize them to the
neighbourhood each query actually retrieves, and add two lexical signals from a corpus-derived lexicon:

  lex_acr       1 if the query contains a corpus-defined acronym
  lex_sibling   # of 'close siblings' of that acronym (ALL -> AML, CLL, CML): confusable short forms
  hub           mean k-occurrence z-score of the top-k retrieved chunks (per-query hubness:
                 are we retrieving the 'hub' chunks that show up for everything?)
  crowd         1 - mean pairwise cosine distance among top-k chunks (per-query dispersion;
                 high = retrieved set is semantically crowded)
  flat          1 - (s_1 - s_k): flat similarity profile = no chunk clearly wins
  contam        share of top-k chunks that mention a close-sibling acronym/long form but NOT the
                 query's own acronym/long form (retrieval contamination by a confusable entity)
  lowconf       1 - s_1 (weak best match)
  lex_head      (vague setting) size of the disease FAMILY the query names without saying which member
                 ("treatment of leukemia" -> ALL/AML/CLL/CML = 4); 0 if a specific member is named

A(q) = mean of the components' percentile ranks (unsupervised: no labels are used to build A,
so evaluating A against paradigm failures is not circular).
"""
from __future__ import annotations

import re

import numpy as np

COMPONENTS = ["lex_acr", "lex_sibling", "hub", "crowd", "flat", "contam", "lowconf"]   # score A:  acronym settings
COMPONENTS_V2 = COMPONENTS + ["lex_head"]                                             # score A2: vague setting


def k_occurrence(chunk_emb: np.ndarray, k=10) -> np.ndarray:
    """N_k(x): how often each chunk appears among other chunks' k-NN (Radovanović et al. hubness)."""
    sims = chunk_emb @ chunk_emb.T
    np.fill_diagonal(sims, -1)
    nn = np.argpartition(-sims, k, axis=1)[:, :k]
    counts = np.bincount(nn.ravel(), minlength=len(chunk_emb)).astype(float)
    return (counts - counts.mean()) / (counts.std() + 1e-9)


class AmbiguityAnalyzer:
    def __init__(self, chunks: list[dict], chunk_emb: np.ndarray, lexicon: dict, k=10):
        self.chunks, self.emb, self.lex, self.k = chunks, chunk_emb, lexicon, k
        self.hub_z = k_occurrence(chunk_emb, k)
        self.ref: dict[str, np.ndarray] | None = None  # reference distribution for percentile ranks
        # disease families from the corpus lexicon: head noun of the long form -> member acronyms
        fam: dict[str, list[str]] = {}
        for sf, v in lexicon.items():
            if not re.search(r"\b(on|of|for|in|and)\b", v["long"]):
                fam.setdefault(v["long"].split()[-1], []).append(sf)
        self.families = {h: m for h, m in fam.items() if len(m) >= 2}

    def lex_head(self, query: str) -> float:
        ql = query.lower()
        best = 0
        for h, members in self.families.items():
            if not re.search(rf"\b{re.escape(h)}s?\b", ql):
                continue
            named = any(re.search(rf"\b{re.escape(m)}\b", query) or self.lex[m]["long"] in ql for m in members)
            if not named:
                best = max(best, len(members))
        return float(best)

    def _mentions(self, text: str, sf: str) -> bool:
        return bool(re.search(rf"\b{re.escape(sf)}\b", text)) or self.lex[sf]["long"] in text.lower()

    def raw(self, query: str, acronyms: list[str], qv: np.ndarray) -> dict:
        sims = self.emb @ qv
        top = np.argsort(-sims)[: self.k]
        s = sims[top]
        E = self.emb[top]
        pair = E @ E.T
        iu = np.triu_indices(len(top), 1)
        f = {
            "lex_acr": float(bool(acronyms)),
            "lex_sibling": float(max((len(self.lex[a]["close_siblings"]) for a in acronyms), default=0)),
            "hub": float(self.hub_z[top].mean()),
            "crowd": float(pair[iu].mean()),
            "flat": float(1 - (s[0] - s[-1])),
            "lowconf": float(1 - s[0]),
            "top1_sim": float(s[0]),
        }
        contam = 0.0
        if acronyms:
            texts = [self.chunks[i]["text"] for i in top]
            bad = 0
            for t in texts:
                own = any(self._mentions(t, a) for a in acronyms)
                sib = any(self._mentions(t, sb) for a in acronyms for sb in self.lex[a]["close_siblings"]
                          if sb in self.lex)
                bad += int(sib and not own)
            contam = bad / len(texts)
        f["contam"] = contam
        f["lex_head"] = self.lex_head(query)
        return f

    def fit_reference(self, raw_rows: list[dict]):
        self.ref = {c: np.sort([r[c] for r in raw_rows]) for c in COMPONENTS_V2}

    def score(self, f: dict, components: list[str] = COMPONENTS) -> float:
        assert self.ref is not None, "call fit_reference first"
        # mid-rank percentile (handles ties / binary components sensibly)
        pr = [(np.searchsorted(self.ref[c], f[c], "left") + np.searchsorted(self.ref[c], f[c], "right"))
              / (2 * len(self.ref[c])) for c in components]
        return float(np.mean(pr))
