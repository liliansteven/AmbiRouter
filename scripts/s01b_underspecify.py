"""Step 1b: add the vague questions ('amb_un') to queries.jsonl.

"What is required for a diagnosis of CML?" -> "... diagnosis of leukemia?"  (the reference answer stays the same)
Existing amb_un rows are rebuilt and all other rows stay unchanged. Later steps (s03, s04) only process questions
that they have not seen yet.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config, read_jsonl, write_jsonl  # noqa: E402
from ambirouter.data import build_underspecified  # noqa: E402

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
lex = json.load(open(work / "acronym_lexicon.json", encoding="utf-8"))
rows = [r for r in read_jsonl(work / "queries.jsonl") if r["set"] != "amb_un"]
un = build_underspecified(rows, lex)
write_jsonl(work / "queries.jsonl", rows + un)
print(f"amb_un twins: {len(un)}", dict(collections.Counter(r["split"] for r in un)))
orig = {r["uid"]: r["question"] for r in rows}
for r in un[:8]:
    print(f"  {orig[r['qid']]}\n    -> {r['question']}")
