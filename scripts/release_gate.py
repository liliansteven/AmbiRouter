"""Release gate: promote a candidate router config to production ONLY if it does not regress on the held-out test split.

Usage:
  python scripts/release_gate.py --candidate configs/candidate_noA.yaml [--production artifacts/production_router.json]
Exit code 0 = PROMOTED, 1 = BLOCKED (CI fails). Decision is appended to artifacts/release_log.jsonl (audit trail).
"""
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ambirouter.common import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--candidate", required=True)
ap.add_argument("--production", default=str(ROOT / "artifacts" / "production_router.json"))
args = ap.parse_args()

cfg = load_config(args.candidate)
work = Path(cfg["paths"]["work_dir"])
# re-fit + evaluate the candidate config (deterministic: same dev/test split, same cached paradigm runs)
subprocess.run([sys.executable, str(ROOT / "scripts" / "s07_evaluate.py"), "--config", args.candidate, "--no-mlflow"],
               check=True, stdout=subprocess.DEVNULL)
cand = json.load(open(work / "router_release_candidate.json"))
cm = cand["test_metrics"]
prod_p = Path(args.production)
g = cfg["release_gate"]
checks = {}
if prod_p.exists():
    pm = json.load(open(prod_p))["test_metrics"]
    checks["correct_rate"] = (cm["correct_rate"] - pm["correct_rate"] >= g["min_correct_rate_delta"],
                              f"{pm['correct_rate']:.3f} -> {cm['correct_rate']:.3f}")
    checks["hallucination_rate"] = (cm["hallucination_rate"] - pm["hallucination_rate"] <= g["max_hallucination_rate_delta"],
                                    f"{pm['hallucination_rate']:.3f} -> {cm['hallucination_rate']:.3f}")
    checks["mean_tokens"] = (cm["mean_tokens"] <= g["max_mean_tokens_ratio"] * pm["mean_tokens"],
                             f"{pm['mean_tokens']:.0f} -> {cm['mean_tokens']:.0f}")
else:
    checks["bootstrap"] = (True, "no production router yet: first release")

ok = all(v[0] for v in checks.values())
print(f"RELEASE GATE  candidate={args.candidate}")
for k, (passed, msg) in checks.items():
    print(f"  [{'PASS' if passed else 'FAIL'}] {k:20s} {msg}")
print("  DECISION:", "PROMOTED" if ok else "BLOCKED")
cand_hash = hashlib.sha256(Path(args.candidate).read_bytes()).hexdigest()[:12]
with open(work / "release_log.jsonl", "a") as f:
    f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "candidate": args.candidate,
                        "config_sha": cand_hash, "decision": "PROMOTED" if ok else "BLOCKED",
                        "checks": {k: {"pass": v[0], "detail": v[1]} for k, v in checks.items()}}) + "\n")
if ok:
    cand["config_sha"] = cand_hash
    json.dump(cand, open(prod_p, "w"), indent=1)
sys.exit(0 if ok else 1)
