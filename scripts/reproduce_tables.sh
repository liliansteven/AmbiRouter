#!/usr/bin/env bash
# Recompute every result in the report from the cached answers and judgments. CPU only: no GPU and no LLM needed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "=== 1/5 Medical, acronym questions"
"$PY" scripts/s07_evaluate.py --no-mlflow
"$PY" scripts/s08_figures.py

echo "=== 2/5 Medical, vague questions"
"$PY" scripts/s07_evaluate.py --no-mlflow --sets amb amb_un clean --pair amb amb_un --a-col A2 --report-dir report_vague
"$PY" scripts/s08_figures.py --report-dir report_vague --vague-label "Vague name ('leukemia')" \
    --clear-label "Specific name ('CML')" --rq1-title "RQ1: same question, specific vs. vague name"

echo "=== 3/5 Legal"
export AMBIROUTER_CONFIG=configs/legal.yaml
"$PY" scripts/s07_evaluate.py --no-mlflow
"$PY" scripts/s08_figures.py
unset AMBIROUTER_CONFIG

echo "=== 4/5 Abstain gate vs. random withholding"
"$PY" scripts/s09_gate_vs_random.py

echo "=== 5/5 Accuracy lost by each paradigm"
"$PY" scripts/s10_fragility.py
