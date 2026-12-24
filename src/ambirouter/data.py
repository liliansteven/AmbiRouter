"""Corpus chunking, corpus-derived acronym lexicon, and the ambiguity query sets.

Query sets (derived from the RAGRouter-Bench questions, no new annotation needed):
  amb    - original queries containing >=1 corpus-defined acronym          (e.g. "What is required for a diagnosis of CML?")
  amb_cf - counterfactual twin of each amb query, acronyms expanded        ("... diagnosis of chronic myeloid leukemia?")
  amb_un - vague twin of an amb query, acronym replaced by its family name ("... diagnosis of leukemia?")
  clean  - original queries with no acronym
The amb / amb_cf pair differs ONLY in the acronym surface form, so any accuracy gap between
them is a controlled (causal) estimate of the cost of lexical ambiguity for each paradigm.
"""
from __future__ import annotations

import collections
import random
import re

import tiktoken

ROMAN = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"}
ACR_RE = re.compile(r"((?:[A-Za-z][\w\-']*\s+){1,8})\(([A-Z][A-Za-z0-9:]{1,7})\)")


def chunk_corpus(docs: list[dict], size=512, overlap=100, encoding="cl100k_base") -> list[dict]:
    enc = tiktoken.get_encoding(encoding)
    chunks = []
    for d_i, d in enumerate(docs):
        toks = enc.encode(d["context"])
        step = size - overlap
        for c_i, start in enumerate(range(0, max(len(toks) - overlap, 1), step)):
            chunks.append({"chunk_id": len(chunks), "doc_id": d.get("id", d_i), "chunk_idx": c_i,
                           "text": enc.decode(toks[start:start + size])})
    return chunks


def build_acronym_lexicon(text: str) -> dict[str, dict]:
    """Schwartz–Hearst-style 'long form (SF)' extraction from the corpus itself."""
    pairs: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for m in ACR_RE.finditer(text):
        words, sf = m.group(1).split(), m.group(2)
        if sf in ROMAN or sum(c.isupper() for c in sf) < 2:
            continue
        letters = [c for c in sf if c.isalpha()]
        cand = words[-min(len(words), max(len(letters), 2) + 1):]
        while cand and cand[0][0].lower() != sf[0].lower():
            cand = cand[1:]
        if cand:
            pairs[sf][" ".join(cand).lower().strip(" ,;")] += 1
    lex = {}
    for sf, c in pairs.items():
        lf, n = c.most_common(1)[0]
        lex[sf] = {"long": lf, "defs": sum(c.values()),
                   "mentions": len(re.findall(rf"\b{re.escape(sf)}\b", text))}
    # sibling confusability: other acronyms whose long form shares the head noun (leukemia, lymphoma...)
    heads = collections.defaultdict(list)
    for sf, v in lex.items():
        heads[v["long"].split()[-1]].append(sf)
    for sf, v in lex.items():
        sib = [s for s in heads[v["long"].split()[-1]] if s != sf]
        # surface similarity: siblings that share >= half the letters (ALL/AML/CLL/CML)
        v["siblings"] = sib
        v["close_siblings"] = [s for s in sib if len(set(s) & set(sf)) >= max(2, len(sf) // 2)]
    return lex


def find_acronyms(q: str, lex: dict) -> list[str]:
    return [t for t in dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9:]{1,7}\b", q)) if t in lex]


def expand(q: str, acrs: list[str], lex: dict) -> str:
    for a in sorted(acrs, key=len, reverse=True):
        q = re.sub(rf"\b{re.escape(a)}\b", lex[a]["long"], q)
    return q


def head_noun(sf: str, lex: dict) -> str:
    """Disease-family word of an acronym: last word of its long form (CML -> 'leukemia')."""
    return lex[sf]["long"].split()[-1]


def underspecify(q: str, acrs: list[str], lex: dict) -> str | None:
    """Replace each acronym that HAS look-alike siblings by its family name only
    ("diagnosis of CML" -> "diagnosis of leukemia"). The gold answer stays the specific one, so the
    question becomes genuinely ambiguous (several corpus entities fit). Returns None if nothing changed."""
    out = q
    for a in sorted(acrs, key=len, reverse=True):
        if not lex[a]["siblings"]:
            continue                                  # unique family (e.g. CNS) -> not ambiguous, keep
        if re.search(r"\b(on|of|for|in|and)\b", lex[a]["long"]):
            continue                                  # "american joint committee ON cancer": head is not the entity's type
        h, lf = head_noun(a, lex), lex[a]["long"]
        out = re.sub(rf"{re.escape(lf)}\s*\({re.escape(a)}\)", h, out, flags=re.I)  # "long form (SF)"
        out = re.sub(rf"\b{re.escape(lf)}\b", h, out, flags=re.I)
        out = re.sub(rf"\b{re.escape(a)}\b", h, out)
    out = re.sub(r"\b(\w+) \1\b", r"\1", out)          # "leukemia leukemia" -> "leukemia"
    return out if out != q else None


def build_underspecified(rows: list[dict], lex: dict) -> list[dict]:
    """amb_un twins of the amb set (same qid, split, gold answer)."""
    out = []
    for r in rows:
        if r["set"] != "amb":
            continue
        u = underspecify(r["question"], r["acronyms"], lex)
        if u:
            out.append({**r, "uid": r["qid"] + "_un", "set": "amb_un", "question": u})
    return out


def build_query_sets(questions: list[dict], lex: dict, n_clean: int, seed=834) -> list[dict]:
    rows, clean = [], []
    for q in questions:
        acrs = find_acronyms(q["question"], lex)
        base = {"qid": q["id"], "type": q["type"], "answer": q["answer"], "acronyms": acrs}
        if acrs:
            rows.append({**base, "uid": q["id"], "set": "amb", "question": q["question"]})
            rows.append({**base, "uid": q["id"] + "_cf", "set": "amb_cf",
                         "question": expand(q["question"], acrs, lex)})
        else:
            clean.append({**base, "uid": q["id"], "set": "clean", "question": q["question"]})
    rng = random.Random(seed)
    rows += rng.sample(clean, min(n_clean, len(clean)))
    return rows


def split_dev_test(rows: list[dict], dev_fraction=0.5, seed=834) -> list[dict]:
    """Split by ORIGINAL qid so a query and its counterfactual twin never straddle splits."""
    qids = sorted({r["qid"] for r in rows})
    random.Random(seed).shuffle(qids)
    dev = set(qids[: int(len(qids) * dev_fraction)])
    for r in rows:
        r["split"] = "dev" if r["qid"] in dev else "test"
    return rows
