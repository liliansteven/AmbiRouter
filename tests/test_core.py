"""Unit tests for the lexicon, the ambiguity score, the routers, and the evaluation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.ambiguity import COMPONENTS, AmbiguityAnalyzer, k_occurrence  # noqa: E402
from ambirouter.data import build_acronym_lexicon, expand, find_acronyms, split_dev_test  # noqa: E402
from ambirouter.router import (ABSTAIN, PARADIGMS, UtilityRouter, ca_rag_complexity,  # noqa: E402
                               evaluate_policy, oracle_choices)

TEXT = ("Acute lymphoblastic leukemia (ALL) is common in children. Acute myeloid leukemia (AML) affects adults. "
        "Chronic myeloid leukemia (CML) has the Ph chromosome. The central nervous system (CNS) may be involved. "
        "Stage IV (IV) disease is advanced.")


@pytest.fixture
def lex():
    return build_acronym_lexicon(TEXT)


def test_lexicon_extracts_long_forms(lex):
    assert lex["ALL"]["long"] == "acute lymphoblastic leukemia"
    assert lex["CNS"]["long"] == "central nervous system"
    assert "IV" not in lex                       # roman numerals are never acronyms
    assert "AML" in lex["ALL"]["close_siblings"]  # confusable leukemia family


def test_find_and_expand_is_case_sensitive(lex):
    q = "Do all patients with ALL need CNS prophylaxis?"
    assert find_acronyms(q, lex) == ["ALL", "CNS"]   # lowercase 'all' is NOT an acronym
    e = expand(q, find_acronyms(q, lex), lex)
    assert e == "Do all patients with acute lymphoblastic leukemia need central nervous system prophylaxis?"
    assert find_acronyms(e, lex) == []


def test_split_keeps_counterfactual_twins_together():
    rows = [{"qid": f"q{i}", "uid": f"q{i}{s}"} for i in range(50) for s in ("", "_cf")]
    split_dev_test(rows, 0.5, seed=1)
    by = {}
    for r in rows:
        by.setdefault(r["qid"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by.values())


def test_k_occurrence_detects_hub():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(60, 8))
    E[0] = E[1:].mean(0)  # centroid point = hub
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    z = k_occurrence(E, k=5)
    assert z.argmax() == 0


def test_ambiguity_score_in_unit_interval(lex):
    rng = np.random.default_rng(0)
    E = rng.normal(size=(20, 8)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    chunks = [{"text": "acute myeloid leukemia AML treatment"} for _ in range(20)]
    an = AmbiguityAnalyzer(chunks, E, lex, k=5)
    rows = [an.raw("q", ["ALL"] if i % 2 else [], E[i]) for i in range(20)]
    an.fit_reference(rows)
    s = [an.score(r) for r in rows]
    assert all(0 <= x <= 1 for x in s)
    assert rows[1]["contam"] == 1.0          # every retrieved chunk is about the sibling AML, none about ALL
    assert set(COMPONENTS) <= set(rows[0])


def test_carag_complexity_bounds():
    assert ca_rag_complexity("CML?") < 0.1
    assert ca_rag_complexity(" ".join(["how why compare explain"] * 10)) == 1.0


def _toy():
    uids = [f"u{i}" for i in range(8)]
    tab, feats = [], []
    for i, u in enumerate(uids):
        amb = i < 4
        feats.append({"uid": u, "type": "single_hop", "A": 0.9 if amb else 0.1, "top1_sim": 0.3 if amb else 0.8,
                      "set": "amb" if amb else "clean", "carag_bucket": "low"})
        for b in PARADIGMS:
            ok = (b == "hybrid") if amb else (b in ("naive", "hybrid"))
            tab.append({"uid": u, "paradigm": b, "correct": int(ok), "hallucinated": int(not ok),
                        "latency_ms": {"llm_only": 1, "naive": 2, "graph": 4, "hybrid": 6, "iterative": 8}[b],
                        "total_tokens": {"llm_only": 10, "naive": 20, "graph": 40, "hybrid": 60, "iterative": 80}[b],
                        "set": feats[-1]["set"]})
    return pd.DataFrame(tab), pd.DataFrame(feats)


def test_ambiguity_term_moves_ambiguous_queries_off_naive():
    tab, feats = _toy()
    # cost-sensitive operator: blind router prefers cheap naive (U=.15) over hybrid (U=-.05) everywhere
    w = {"quality": 1.0, "latency": 0.7, "cost": 0.7, "ambiguity": 1.0}
    blind = UtilityRouter("b", "none", w).fit(tab, feats)
    aware = UtilityRouter("a", "none", w, use_ambiguity=True).fit(tab, feats)
    aware.s_b = {"llm_only": 1, "naive": 1, "graph": 0.5, "hybrid": 0, "iterative": 0.5}
    f = feats.set_index("uid")
    assert blind.route(f.loc["u0"])[0] == aware.route(f.loc["u7"])[0] == "naive"
    assert aware.route(f.loc["u0"])[0] == "hybrid"


def test_oracle_and_policy_eval():
    tab, feats = _toy()
    orc = oracle_choices(tab)
    assert orc["u0"] == "hybrid" and orc["u7"] == "naive"
    e = evaluate_policy({**orc, "u1": ABSTAIN}, tab, feats)
    assert e["abstain_rate"] == 1 / 8 and e["hallucination_rate"] == 0
    assert e["correct_rate"] == 7 / 8
