"""Step 5: Adaptive-RAG baseline (Jeong et al., NAACL'24) — faithful re-training of its complexity classifier.

Recipe from the official repo (classifier/run/run_large_train_gpt.sh): T5-large, seq2seq question -> 'A'|'B'|'C',
lr 3e-5, batch 32, train on gpt/binary_silver (silver labels + dataset inductive bias), predict by comparing
first-step decoder logits of tokens A/B/C. We then apply the trained classifier, zero-shot, to our questions
and map A->llm_only, B->naive (single-step), C->iterative (multi-step), exactly as the paper's strategies.
"""
import argparse
import json
import sys
import tarfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, T5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ambirouter.common import load_config, read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="t5-large")
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--predict-only", action="store_true",
                help="skip training; label queries with an already-trained classifier (new query sets / corpora)")
ap.add_argument("--model-path", default=None, help="trained classifier dir (default: <work_dir>/adaptive_rag/model)")
args = ap.parse_args()

cfg = load_config()
work = Path(cfg["paths"]["work_dir"])
out_dir = work / "adaptive_rag"
out_dir.mkdir(exist_ok=True)

base = "classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/gpt"
with tarfile.open(cfg["paths"]["adaptive_rag_data"]) as tf:
    train = json.load(tf.extractfile(f"./{base}/binary_silver/train.json"))
    valid = json.load(tf.extractfile(f"./{base}/silver/valid.json"))
print(f"train={len(train)} valid={len(valid)}")

dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.model)
model = T5ForConditionalGeneration.from_pretrained(args.model).to(dev)
label_ids = [tok(x).input_ids[0] for x in "ABC"]


def collate(batch):
    enc = tok([b["question"] for b in batch], max_length=384, truncation=True, padding=True, return_tensors="pt")
    lab = tok([b.get("answer", "A") for b in batch], return_tensors="pt", padding=True).input_ids
    lab[lab == tok.pad_token_id] = -100
    enc["labels"] = lab
    return enc


@torch.no_grad()
def predict(questions, bs=64):
    model.eval()
    preds = []
    for i in range(0, len(questions), bs):
        enc = tok(questions[i:i + bs], max_length=384, truncation=True, padding=True, return_tensors="pt").to(dev)
        start = torch.full((enc.input_ids.shape[0], 1), model.config.decoder_start_token_id, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc, decoder_input_ids=start).logits[:, 0, :]
        preds += ["ABC"[j] for j in logits[:, label_ids].argmax(-1).tolist()]
    return preds


opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
dl = DataLoader(train, batch_size=32, shuffle=True, collate_fn=collate)
best = -1
for ep in range(0 if args.predict_only else args.epochs):
    model.train()
    for batch in tqdm(dl, desc=f"epoch {ep + 1}", leave=False):
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    acc = sum(p == v["answer"] for p, v in zip(predict([v["question"] for v in valid]), valid)) / len(valid)
    print(f"epoch {ep + 1}: valid acc={acc:.3f} (paper reports ~54.5% for T5-large)")
    if acc > best:
        best = acc
        model.save_pretrained(out_dir / "model")
        tok.save_pretrained(out_dir / "model")

model_path = Path(args.model_path) if args.model_path else out_dir / "model"
model = T5ForConditionalGeneration.from_pretrained(model_path).to(dev)
Q = read_jsonl(work / "queries.jsonl")
preds = predict([q["question"] for q in Q])
mapping = {"A": "llm_only", "B": "naive", "C": "iterative"}
with open(out_dir / "predictions.json", "w") as f:
    json.dump({q["uid"]: {"level": p, "paradigm": mapping[p]} for q, p in zip(Q, preds)}, f, indent=0)
print(f"best valid acc={best:.3f}; level distribution:",
      {k: preds.count(k) for k in "ABC"})
