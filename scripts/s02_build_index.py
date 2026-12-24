"""Step 2: dense index (chunk embeddings) + knowledge graph (LLM triplet extraction -> entity graph)."""
import argparse
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import LLM, Embedder, load_config, parse_json, read_jsonl  # noqa: E402
from ambirouter.paradigms import build_graph, triplet_messages  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-graph", action="store_true")
args = ap.parse_args()

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
chunks = read_jsonl(work / "chunks.jsonl")
emb = Embedder.get(cfg["models"]["embedder"])

if not (work / "chunk_emb.npy").exists():
    np.save(work / "chunk_emb.npy", emb.encode([c["text"] for c in chunks]))
    print("chunk embeddings saved")

if args.skip_graph:
    sys.exit(0)

# ---- triplet extraction (resumable cache)
cache_p = work / "triplets.jsonl"
done = {}
if cache_p.exists():
    for r in read_jsonl(cache_p):
        done[r["chunk_id"]] = r["triplets"]
todo = [c for c in chunks if c["chunk_id"] not in done]
llm = LLM(cfg["models"]["generator"], cfg["models"]["ollama_url"], cfg["models"]["num_ctx"])


def extract(c):
    txt, u = llm.chat(triplet_messages(c["text"]), temperature=0.0, max_tokens=1200)
    t = parse_json(txt, [])
    if isinstance(t, dict):  # some models wrap the list
        t = next((v for v in t.values() if isinstance(v, list)), [])
    return {"chunk_id": c["chunk_id"], "triplets": t if isinstance(t, list) else [],
            "tokens": u.total_tokens}


with open(cache_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(cfg["models"]["parallel"]) as ex:
    for r in tqdm(ex.map(extract, todo), total=len(todo), desc="triplets"):
        done[r["chunk_id"]] = r["triplets"]
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()

G, entities = build_graph(done)
with open(work / "graph.pkl", "wb") as f:
    pickle.dump({"G": G, "entities": entities}, f)
np.save(work / "entity_emb.npy", emb.encode(entities, batch_size=128))
print(f"graph: {G.number_of_nodes()} entities, {G.number_of_edges()} edges")
