# AmbiRouter: Ambiguity-Aware Utility Routing over Five RAG Paradigms

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**AmbiRouter selects one of five RAG paradigms for each question, and it declines to answer when a question is too vague to
trust the result.** It weighs expected quality, latency, token cost, and a *measured* ambiguity penalty in one utility
function, before any text is generated.

Individual course project for CISC 834, Queen's University, by Lilian Younan.

[Example](#a-short-example) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[LLMOps](#llmops) ·
[Full pipeline](#run-the-full-pipeline-gpu) ·
[Repository structure](#repository-structure) ·
[Limitations](#limitations)

## A short example

The medical textbook in our experiments covers five types of leukemia. Here is one test question, asked in two ways:

| Question | Answer of NaiveRAG | Grade |
|---|---|---|
| Which blood cell types are increased in **CML**? | "In CML, there are usually too many white blood cells (granulocytes). …" | correct |
| Which blood cell types are increased in **leukemia**? | "White blood cells (lymphoblasts) are increased in leukemia, specifically in ALL." | incorrect (hallucination) |

The second answer sounds confident, but it describes ALL, a different type of leukemia. None of the five paradigms answers
the vague version correctly. AmbiRouter detects the problem before it generates an answer, and asks for more detail:

```
ambiguity score of the question        0.676   above the threshold 0.484
similarity of the best passage         0.622   below the threshold 0.660
decision                               abstain
```

## How it works

![Architecture of AmbiRouter](docs/architecture.png)

The offline pipeline measures how each paradigm behaves. The online pipeline uses these values to select one paradigm or to
abstain. Orange boxes mark the main contributions.

For a question $q$, the router computes the utility of every paradigm $b$ and selects the highest:

$$U(b \mid q) = w_Q \hat{Q}(b,q) - w_L \hat{L}(b) - w_C \hat{C}(b) - w_A s_b A(q)$$

| Term | Meaning |
|---|---|
| $\hat{Q}(b,q)$ | accuracy of paradigm $b$ on development questions of the same type |
| $\hat{L}(b)$ and $\hat{C}(b)$ | normalized mean latency and token cost of $b$ on development data |
| $s_b$ | sensitivity of $b$ to ambiguity, measured from matched question pairs |
| $A(q)$ | ambiguity score of the question, computed from the corpus before generation |

| Paradigm | How it answers |
|---|---|
| LLM-only | without retrieval |
| NaiveRAG | with the most similar passages |
| GraphRAG | with passages found through a knowledge graph |
| HybridRAG | with vector search and graph search combined |
| IterativeRAG | with up to three rounds of retrieval |

Two gates control the risk:

* The **abstain gate** checks every question. It withholds the answer when the ambiguity score is high and even the best
  passage is not similar enough. Both thresholds are calibrated on development data.
* The **release gate** checks every new router configuration. It promotes a configuration only if accuracy does not drop,
  hallucinations do not increase, and tokens grow by at most 10%.

## Results

Each cell shows **correct answers / hallucinations / mean tokens per question** on the test questions.

| Policy | Medical, acronym questions (n = 894) | Medical, vague questions (n = 844) | Legal (n = 660) |
|---|---|---|---|
| CA-RAG (adapted) | 25.1% / 23.5% / 1,549 | 16.8% / 39.3% / 282 | 26.8% / 12.3% / 3,814 |
| Adaptive-RAG (retrained) | 28.0% / 23.9% / 2,515 | 24.2% / 29.3% / 2,759 | 13.5% / 7.7% / 7,638 |
| Always NaiveRAG | 36.6% / 16.7% / 3,562 | 29.3% / 24.3% / 3,568 | 27.0% / 12.6% / 3,798 |
| **AmbiRouter without gate** | 33.1% / 17.8% / 3,544 | 16.8% / 39.3% / 282 | 25.2% / 10.0% / 2,354 |
| **AmbiRouter with gate** | 33.1% / 17.8% / 3,544 (0% withheld) | 10.4% / 18.6% / 144 (49.3% withheld) | 23.6% / 7.9% / 1,929 (15.2% withheld) |

* **Vague names hurt every paradigm.** Replacing "CML" with "leukemia" reduces accuracy by 6.5 to 19.6 points. Acronyms
  alone cause no significant loss on the Medical corpus.
* **AmbiRouter outperforms both published routers on Medical acronym questions**, by 8.1 points (CA-RAG) and 5.1 points
  (Adaptive-RAG), computed from unrounded rates.
* **The penalty alone is not enough.** It gives no significant gain over the same router without it, and always using
  NaiveRAG is more accurate.
* **Fixed cost weights can fail.** When vague questions enter the data, the router sends every question to LLM-only, the
  cheapest paradigm.
* **The abstain gate limits the damage.** In that setting, it reduces hallucinations from 39.3% to 18.6% by withholding
  about half of the answers.

<p align="center">
  <img src="artifacts/report_vague/figures/rq1_counterfactual.png" width="56%" alt="Accuracy of each paradigm with a specific and a vague name">
  <img src="artifacts/report_vague/figures/gate.png" width="42%" alt="Hallucinations and correct answers when the abstain gate withholds questions">
</p>

*Left: accuracy of each paradigm on 551 matched questions. Right: effect of the abstain gate compared with random withholding.*

## Quick start

No GPU and no LLM are needed. All 18,395 answers and their grades are stored in this repository.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt

pytest -q tests                       # 8 unit tests
bash scripts/reproduce_tables.sh      # recomputes the result tables and figures in about one minute
```

The script overwrites the stored results with the same values (tested with Python 3.12, NumPy 2.5, pandas 3.1, SciPy 1.18,
scikit-learn 1.10, and Matplotlib 3.11). With older versions (for example scikit-learn 1.4), the learned router with
ambiguity signals (`learned_withA`) changes by about 0.2 points, and nothing else changes visibly.

<details>
<summary><b>Where to find each result of the project report</b></summary>

| Folder | Experiment |
|---|---|
| `artifacts/report` | Medical, acronym questions |
| `artifacts/report_vague` | Medical, vague questions |
| `artifacts_legal/report` | Legal (only 43 acronym pairs, too few for conclusions about ambiguity) |

| In the report | File |
|---|---|
| Table V, measured values | `artifacts/router_release_candidate.json`, `artifacts/report_vague/router_release_candidate.json` |
| Table VI, effect of vague names | `artifacts/report_vague/rq1_counterfactual_gap.csv` |
| Table VII, routing results | `router_comparison_test.csv` in each folder |
| Table VIII, release gate | `artifacts/release_log.jsonl` |
| Fig. 2 and random withholding | `artifacts/report_vague/figures/gate.png`, `gate_vs_random.json` |
| RQ1, effect of acronyms | `artifacts/report/rq1_counterfactual_gap.csv` |
| RQ1 and RQ3, confidence intervals | `bootstrap_ci.json` in each folder |
| RQ2, detection of vague questions (AUC) | `artifacts/report_vague/rq1_signal_auc_vague_vs_clear.csv` |
| RQ2, latency and token prediction | `latency_token_prediction.csv` in each folder, `gate_latency.json` |

</details>

<details>
<summary><b>Names used in the result files</b></summary>

| Name | Meaning |
|---|---|
| `clean` | questions without an acronym |
| `amb` | questions with an acronym, as in the benchmark ("CML") |
| `amb_cf` | the same questions with the full name ("chronic myeloid leukemia") |
| `amb_un` | the same questions with a vague name ("leukemia"), Medical only |
| `carag_3term`, `adaptive_rag` | CA-RAG and Adaptive-RAG |
| `utility_3term` | AmbiRouter without the ambiguity penalty |
| `learned_noA`, `learned_withA` | learned router without and with the ambiguity signals |
| `ambi_4term`, `ambi_4term_gate` | AmbiRouter without and with the abstain gate |

</details>

## LLMOps

A router can lose quality silently when a weight or a threshold changes. This project therefore treats each router
configuration as a software release.

| Practice | Implementation |
|---|---|
| Versioned configuration | one YAML file in `configs/` defines models, retrieval, weights, seed, and release rules |
| Experiment tracking | MLflow records parameters, metrics, and result files (`scripts/s07_evaluate.py`) |
| Continuous integration | GitHub Actions runs the tests on every push, and the release gate on pull requests that change a candidate |
| Release gate | `scripts/release_gate.py` promotes or blocks a candidate and records the reason in `artifacts/release_log.jsonl` |
| Decision logs | the service logs the router version, ambiguity signals, utilities, route, tokens, and latency of each request |
| Monitoring | `GET /v1/metrics` reports the share of each route and the mean ambiguity score |

Try the release gate with a configuration that removes the ambiguity penalty:

```bash
python scripts/release_gate.py --candidate configs/candidate_noA.yaml
```

```
RELEASE GATE  candidate=configs/candidate_noA.yaml
  [FAIL] correct_rate         0.352 -> 0.309
  [PASS] hallucination_rate   0.177 -> 0.170
  [PASS] mean_tokens          3847 -> 2162
  DECISION: BLOCKED
```

The gate compares the candidate with the current production router (`configs/candidate_wA1.yaml`) and exits with code 1, so a
pull request with this configuration fails. It also writes the results of the candidate to `artifacts/report`; run
`bash scripts/reproduce_tables.sh` to restore the results of the default configuration.

## Run the full pipeline (GPU)

The experiments ran on one RTX 3090 with [Ollama](https://ollama.com) serving Llama-3.1-8B (generator) and Qwen2.5-14B
(judge), and with BGE-M3 embeddings.

1. Install the full requirements: `pip install -r requirements-full.txt`.
2. Pull the two Ollama models named in `configs/default.yaml`.
3. Download the data as described in [`data/README.md`](data/README.md).
4. Run `bash run_pipeline.sh`. Every step stores its output, so an interrupted run resumes. To generate all answers from
   scratch, first move `artifacts/` and `artifacts_legal/` elsewhere, because finished questions are skipped.

| Script | Purpose |
|---|---|
| `s01_prepare`, `s01b_underspecify` | passages, acronym lexicon, question sets, development/test split |
| `s02_build_index` | vector index and knowledge graph |
| `s03_run_paradigms`, `s04_judge` | answers of all five paradigms, graded by the LLM judge |
| `s05_train_adaptive_rag` | T5-Large classifier of the Adaptive-RAG baseline |
| `s06_features` | ambiguity signals and complexity of every question |
| `s07_evaluate`, `s08_figures` | routers, statistics, and figures |
| `s09_gate_vs_random` | abstain gate compared with random withholding |
| `s10_fragility` | accuracy lost by each paradigm |

After the pipeline has built the index, start the service and send a question:

```bash
uvicorn ambirouter.service:app --app-dir src

curl -X POST http://localhost:8000/v1/query -H "Content-Type: application/json" \
     -d '{"question": "Which blood cell types are increased in leukemia?"}'
```

The response contains the route, the ambiguity score, the utility of every paradigm, and the answer or the reason for
abstaining.

## Repository structure

```
src/ambirouter/       five paradigms, ambiguity score, routers, and FastAPI service
scripts/              pipeline steps s01 to s10, release gate, and reproduce_tables.sh
configs/              Medical (default.yaml), Legal, and two release candidates
artifacts/            Medical corpus: questions, stored answers, grades, and results
artifacts_legal/      Legal corpus: the same files
data/                 where to download the corpora
tests/                unit tests
slides/               presentation of the project
docs/                 architecture figure
.github/workflows/    continuous integration
```

## Limitations

* The vague questions follow one rewriting rule. They were not written by real users.
* One LLM judge grades all answers, without a manual audit.
* The study uses one generator (Llama-3.1-8B, 4-bit) and two corpora. Legal has only 43 acronym pairs.
* The release gate compares candidates on the test questions, so a promoted configuration needs confirmation on new data.

## Data, prior work, and license

The questions and reference answers come from
[RAGRouter-Bench](https://huggingface.co/datasets/Chaplain0908/RAGRouter); the reworded versions are ours. This project
builds on three papers:

* Z. Wang et al., "RAGRouter-Bench: A dataset and benchmark for adaptive RAG routing," 2026,
  [arXiv:2602.00296](https://arxiv.org/abs/2602.00296)
* S. Mishra, "Cost-aware query routing in RAG: Empirical analysis of retrieval depth tradeoffs" (CA-RAG), 2026,
  [arXiv:2606.02581](https://arxiv.org/abs/2606.02581)
* S. Jeong et al., "Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity,"
  NAACL 2024, [arXiv:2403.14403](https://arxiv.org/abs/2403.14403)

The code is released under the [MIT license](LICENSE). The prompts in `src/ambirouter/prompts.py` are copied from
RAGRouter-Bench, which also uses the MIT license. The questions, reference answers, and quoted passages belong to their
original authors.

The `config_sha` values in `artifacts/release_log.jsonl` were computed before the data paths in the configuration files were
changed for this repository.
