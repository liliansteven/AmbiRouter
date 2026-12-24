"""Step 3: execute every paradigm on every query variant -> artifacts/runs/<paradigm>.jsonl (resumable).

This rebuilds, locally, the (query, corpus, method, performance) table RAGRouter-Bench did not release.
"""
import argparse
import json
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config, read_jsonl  # noqa: E402
from ambirouter.paradigms import Paradigms  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--paradigms", nargs="+", default=None)
ap.add_argument("--limit", type=int, default=None, help="first N queries (smoke test)")
ap.add_argument("--sets", nargs="+", default=["amb", "amb_cf", "clean"])
args = ap.parse_args()

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
(work / "runs").mkdir(exist_ok=True)
queries = [q for q in read_jsonl(work / "queries.jsonl") if q["set"] in args.sets]
# interleave so that a partial run is still balanced across sets/splits
queries.sort(key=lambda q: (zlib.crc32(q["qid"].encode()), q["set"]))  # stable across runs
if args.limit:
    queries = queries[: args.limit]
P = Paradigms(work, cfg)

for name in args.paradigms or cfg["paradigms"]:
    out_p = work / "runs" / f"{name}.jsonl"
    done = {r["uid"] for r in read_jsonl(out_p)} if out_p.exists() else set()
    todo = [q for q in queries if q["uid"] not in done]
    lock = threading.Lock()

    def job(q):
        res = P.run(name, q["question"])
        return {"uid": q["uid"], "paradigm": name, **res}

    with open(out_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(cfg["models"]["parallel"]) as ex:
        for r in tqdm(ex.map(job, todo), total=len(todo), desc=name):
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
