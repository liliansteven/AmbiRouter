"""Step 4: LLM-as-a-Judge (RAGRouter-Bench ternary protocol) -> correct / incorrect / incomplete.

incorrect  = a confident wrong answer  -> our HALLUCINATION measure
incomplete = refusal / partial        -> safe failure
Judge model differs from the generator family to limit self-preference bias.
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter import prompts as P  # noqa: E402
from ambirouter.common import LLM, load_config, parse_json, read_jsonl  # noqa: E402
from ambirouter.paradigms import is_refusal  # noqa: E402

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
Q = {q["uid"]: q for q in read_jsonl(work / "queries.jsonl")}
judge = LLM(cfg["models"]["judge"], cfg["models"]["ollama_url"], 4096)
out_p = work / "judgments.jsonl"
done = {(r["uid"], r["paradigm"]) for r in read_jsonl(out_p)} if out_p.exists() else set()

todo = []
for p in cfg["paradigms"]:
    rp = work / "runs" / f"{p}.jsonl"
    if rp.exists():
        todo += [r for r in read_jsonl(rp) if (r["uid"], p) not in done]


def job(r):
    q = Q[r["uid"]]
    if is_refusal(r["answer"]):  # RRB rule: refusal -> incomplete (no judge call needed)
        return {"uid": r["uid"], "paradigm": r["paradigm"], "label": "incomplete", "reason": "refusal"}
    # judge always sees the ORIGINAL question wording, so amb and amb_cf are graded identically
    msg = [{"role": "system", "content": P.ANSWER_LABEL_SYSTEM},
           {"role": "user", "content": f"Question: {Q[q['qid']]['question'] if q['qid'] in Q else q['question']}"
                                       f"\n\nGround Truth Answer: {q['answer']}\n\nPredicted Answer: {r['answer']}"}]
    txt, _ = judge.chat(msg, temperature=0.0, max_tokens=120, json_mode=True)
    d = parse_json(txt, {})
    lab = str(d.get("label", "")).lower() if isinstance(d, dict) else ""
    if lab not in ("correct", "incorrect", "incomplete"):
        lab = "incomplete"
    return {"uid": r["uid"], "paradigm": r["paradigm"], "label": lab,
            "reason": d.get("reason", "") if isinstance(d, dict) else ""}


lock = threading.Lock()
with open(out_p, "a", encoding="utf-8") as f, ThreadPoolExecutor(cfg["models"]["parallel"]) as ex:
    for res in tqdm(ex.map(job, todo), total=len(todo), desc="judge"):
        with lock:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
