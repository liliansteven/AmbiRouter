"""Shared utilities: config, IO, local LLM client with token/latency telemetry, embedder."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    # AMBIROUTER_CONFIG lets the same scripts run another corpus (e.g. configs/legal.yaml) unchanged
    path = Path(path or os.environ.get("AMBIROUTER_CONFIG") or ROOT / "configs" / "default.yaml")
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ("raw_dir", "work_dir", "adaptive_rag_data"):
        cfg["paths"][k] = str((ROOT / cfg["paths"][k]).resolve())
    Path(cfg["paths"]["work_dir"]).mkdir(parents=True, exist_ok=True)
    cfg["models"]["ollama_url"] = os.environ.get("OLLAMA", cfg["models"]["ollama_url"])  # container override
    return cfg


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f.read().split("\n") if l.strip()]


def write_jsonl(path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def est_tokens(text: str) -> int:
    """Same approximation RAGRouter-Bench uses for context budgeting (len/4)."""
    return len(text) // 4 if text else 0


# --------------------------------------------------------------------------- LLM
@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0

    def add(self, other: "Usage"):
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency_ms += other.latency_ms
        self.calls += other.calls
        return self

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "llm_latency_ms": round(self.latency_ms, 1),
                "llm_calls": self.calls}


class LLM:
    """Thin client for Ollama's native /api/chat (exact token counts = our 'billed tokens')."""

    def __init__(self, model: str, url: str, num_ctx: int = 8192):
        self.model, self.url, self.num_ctx = model, url.rstrip("/"), num_ctx
        self.session = requests.Session()

    def chat(self, messages: list[dict], temperature=0.3, max_tokens=400, json_mode=False,
             retries=3) -> tuple[str, Usage]:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": self.num_ctx},
        }
        if json_mode:
            body["format"] = "json"
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                r = self.session.post(f"{self.url}/api/chat", json=body, timeout=600)
                r.raise_for_status()
                d = r.json()
                u = Usage(d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                          (time.perf_counter() - t0) * 1000, 1)
                return d["message"]["content"].strip(), u
            except Exception as e:  # noqa: BLE001
                if attempt == retries - 1:
                    print(f"[LLM] failed after {retries} tries: {e}")
                    return "", Usage(0, 0, (time.perf_counter() - t0) * 1000, 1)
                time.sleep(2 * (attempt + 1))
        return "", Usage()


def parse_json(text: str, default):
    if not text:
        return default
    t = text.strip()
    if "```" in t:
        t = t.split("```")[1].removeprefix("json").strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\[.*\]|\{.*\})", t, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    return default


# --------------------------------------------------------------------------- Embedder
import threading  # noqa: E402

_EMB_LOCK = threading.Lock()


class Embedder:
    _inst: dict = {}

    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(name, device=dev)
        if dev == "cuda":
            self.model.half()

    @classmethod
    def get(cls, name: str) -> "Embedder":
        if name not in cls._inst:
            cls._inst[name] = cls(name)
        return cls._inst[name]

    def encode(self, texts: list[str], batch_size=32):
        import numpy as np
        with _EMB_LOCK:  # paradigms run in threads; serialize GPU encoder calls
            v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                  show_progress_bar=len(texts) > 500, convert_to_numpy=True)
        return v.astype(np.float32)
