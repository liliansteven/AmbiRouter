"""Step 1: chunk corpus, build acronym lexicon, build amb / amb_cf / clean query sets, split dev/test."""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config, read_jsonl, write_jsonl  # noqa: E402
from ambirouter.data import build_acronym_lexicon, build_query_sets, chunk_corpus, split_dev_test  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n-clean", type=int, default=500)
args = ap.parse_args()

cfg = load_config()
raw, work = Path(cfg["paths"]["raw_dir"]), Path(cfg["paths"]["work_dir"])
docs, questions = read_jsonl(raw / "Corpus.json"), read_jsonl(raw / "Question.json")

c = cfg["chunking"]
chunks = chunk_corpus(docs, c["chunk_size"], c["overlap"], c["encoding"])
write_jsonl(work / "chunks.jsonl", chunks)

lex = build_acronym_lexicon(" ".join(d["context"] for d in docs))
json.dump(lex, open(work / "acronym_lexicon.json", "w", encoding="utf-8"), indent=1)

rows = split_dev_test(build_query_sets(questions, lex, args.n_clean, cfg["evaluation"]["seed"]),
                      cfg["evaluation"]["dev_fraction"], cfg["evaluation"]["seed"])
write_jsonl(work / "queries.jsonl", rows)

print(f"chunks={len(chunks)}  lexicon={len(lex)} acronyms")
print("query sets:", dict(collections.Counter((r["set"], r["split"]) for r in rows)))
print("types in amb:", dict(collections.Counter(r["type"] for r in rows if r["set"] == "amb")))
for r in [x for x in rows if x["set"] in ("amb", "amb_cf")][:6]:
    print(f"  [{r['set']}] {r['question']}")
