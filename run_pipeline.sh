#!/usr/bin/env bash
# Full pipeline (GPU + Ollama). Resumable: every step caches its output and skips finished questions.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
# Medical
"$PY" scripts/s01_prepare.py
"$PY" scripts/s01b_underspecify.py
"$PY" scripts/s02_build_index.py
"$PY" scripts/s03_run_paradigms.py --sets amb amb_cf clean amb_un
"$PY" scripts/s04_judge.py
"$PY" scripts/s05_train_adaptive_rag.py --epochs 20
"$PY" scripts/s06_features.py
# Legal (reuses the trained classifier)
export AMBIROUTER_CONFIG=configs/legal.yaml
"$PY" scripts/s01_prepare.py --n-clean 2000
"$PY" scripts/s02_build_index.py
"$PY" scripts/s03_run_paradigms.py
"$PY" scripts/s04_judge.py
"$PY" scripts/s05_train_adaptive_rag.py --predict-only --model-path artifacts/adaptive_rag/model
"$PY" scripts/s06_features.py
unset AMBIROUTER_CONFIG
bash scripts/reproduce_tables.sh
