# ReviewInsight AI

**Abstract.** I evaluate LLM analysis of 175 warehouse employee reviews with
a LangChain ReAct/RAG agent. Thirty prompt-engineering experiments reach 91%
theme F1 and 88% sentiment agreement; LoRA-DPO distillation into Qwen2.5-0.5B
(30x smaller) improves risk-label agreement 33 points to 74%. Evaluation uses
silver labels, not human gold labels; agreement figures measure consistency with the labeling process. They do not measure ground-truth accuracy.

## Contents

- [The problem](#the-problem)
- [What the system actually does](#what-the-system-actually-does)
- [Architecture](#architecture)
- [Dataset summary and provenance](#dataset-summary-and-provenance)
- [Methodology](#methodology)
- [Results (validated)](#results-validated)
- [Evaluation limitations (read before citing anything)](#evaluation-limitations-read-before-citing-anything)
- [Installation](#installation)
- [Offline quick start (no API key)](#offline-quick-start-no-api-key)
- [Optional: OpenAI-enabled usage](#optional-openai-enabled-usage)
- [API and dashboard](#api-and-dashboard)
- [Tests and verification](#tests-and-verification)
- [Repository structure](#repository-structure)
- [Security, privacy, ethics, licensing](#security-privacy-ethics-licensing)
- [Known limitations and future work](#known-limitations-and-future-work)
- [Alignment extension: DPO on silver preferences](#alignment-extension-dpo-on-silver-preferences)


An end-to-end LLM pipeline that analyzes warehouse employee reviews -- sentiment, themes, and retention-risk classification -- with a tool-using agent, a prompt A/B-testing harness, and an honest evaluation framework.

> **This is a portfolio/research prototype.** It is not production software,
> and nothing in it serves real traffic -- the public streamlit demos are read-only
> (a fixture-data dashboard, an offline dpo demo). all evaluation numbers are
> agreement with LLM-generated labels -- not accuracy against human ground truth.

---

## The problem

Employee reviews on Glassdoor, Reddit, and YouTube hold early warnings about
workplace problems -- safety issues, burnout, management failures -- but they
are unstructured, spread across platforms, and impossible to aggregate
manually. This project explores whether an LLM pipeline can turn that text
into structured, queryable signals.

## What the system actually does

- **Data pipeline**: merges Glassdoor reviews, Reddit posts, and YouTube
  transcript chunks into one schema ([`src/processing/merge_sources.py`](src/processing/merge_sources.py)).
- **LLM labeling**: six prompt templates (zero-shot → detailed, few-shot,
  chain-of-thought) score each review 1–5, tag up to 3 themes from a fixed
  taxonomy, and assign a low/medium/high review-risk class
  ([`src/prompts/templates.py`](src/prompts/templates.py)).
- **Agentic analyzer (primary: LangChain)**: an iterative tool-calling loop --
  the LLM picks and chains tools (retrieval → sentiment → anomaly detection)
  from prior observations, via LangChain's `create_agent`
  ([`src/agent/react_agent.py`](src/agent/react_agent.py), optional
  `langchain`/`langchain-openai`). A plan-once sequential baseline
  (one planning call, then fixed tool order -- no re-planning) is kept for
  comparison ([`src/agent/controller.py`](src/agent/controller.py));
  `compare_agents.py` benchmarks both. Both engines share one
  `ToolRegistry` and one result schema.
- **Context retrieval**: lightweight TF-IDF vector store (keyword-overlap
  search -- no embeddings, no serialization), works offline on a fresh clone
  ([`src/agent/embeddings.py`](src/agent/embeddings.py));
  an optional sentence-transformers backend is supported.
- **Memory + drift detection**: analyses append to a JSONL log; theme
  distributions are compared against a baseline with KL divergence
  ([`src/agent/memory.py`](src/agent/memory.py), [`src/agent/drift.py`](src/agent/drift.py)).
- **Interfaces**: FastAPI service ([`api/main.py`](api/main.py)) and a
  Streamlit dashboard ([`dashboard/app.py`](dashboard/app.py)).

## Architecture

```mermaid
flowchart TD
    subgraph DATA["Data pipeline"]
        G["Glassdoor CSV (manual copy)"] --> M["merge_sources.py"]
        R["Reddit posts (manual + Pushshift*)"] --> M
        Y["YouTube transcripts"] --> M
        M --> RF["reviews_final.jsonl"]
    end
    subgraph AGENT["Agent (LangChain tool-calling loop)"]
        P["LLM decides next tool<br/>from observations so far"] --> EX["Tool execution<br/>(shared ToolRegistry)"]
        EX -->|"observation"| P
        EX --> T1["retrieve_similar_reviews<br/>(TF-IDF store)"]
        EX --> T2["analyze_sentiment"]
        EX --> T3["detect_anomaly"]
        T2 --> FA["final_analysis<br/>sentiment / themes / risk"]
    end
    RF -->|RF text| AGENT
    RF --> DB[("DuckDB<br/>reviews + analyses + KPIs")]
    DB --> API["FastAPI"]
    DB --> DASH["Streamlit dashboard"]
    subgraph EVAL["Evaluation harness"]
        L["silver labels<br/>(gpt-4o-mini, v2/v3/v6)"] --> E["leave-one-prompt-out<br/>agreement metrics"]
        E --> RES["rescored_crossval_summary.json"]
    end
    RF --> L
```

\* The Pushshift Reddit scraper no longer works (HTTP 403 since 2023); the
manual-entry path and the shipped fixtures are what make the pipeline
runnable today.

## Dataset summary and provenance

| Source | Local corpus | Tracked here |
|---|---|---|
| Glassdoor | 100 reviews (manual copy, 2024–2025) | header-only template |
| Reddit | 57 posts (37 manual paste, 25 Pushshift) | 3 synthetic posts |
| YouTube | 18 transcript chunks (from 4 of 8 videos) | 1 synthetic video |
| **Merged** | **175 reviews** (`reviews_final.jsonl` locally) | **9 synthetic reviews** |

The repository **does not redistribute third-party review or transcript
text**. Tracked files under `data/` are small hand-authored synthetic
fixtures with the same schema, so tests and demos run on a fresh clone; the
committed `data/evaluation/` summary is aggregate metrics only (no review
text). The real corpus is kept locally in gitignored `data_local/`. Full details,
collection dates, licensing uncertainty, and known provenance gaps:
**[DATASET_CARD.md](DATASET_CARD.md)**.

## Methodology

1. **Silver labeling** -- LLM-generated reference labels (no human labels;
   that is why every metric below says *agreement*). See
   [docs/SILVER_LABELS_GUIDE.md](docs/SILVER_LABELS_GUIDE.md).
2. **Prompt A/B testing** -- 6 prompt versions; `k_shot` is a runtime setting
   that prepends few-shot examples (every template ships the same examples,
   so a prompt named "Zero-shot" is only zero-shot at `k_shot=0`).
3. **Leakage-controlled evaluation** -- splits by unique review ID;
   leave-one-prompt-out excludes the evaluated prompt's own labels; results
   report label-row *and* unique-review counts. Details and caveats:
   [docs/EVALUATION.md](docs/EVALUATION.md).

## Results (validated)

The only results file in the repo is
[`data/evaluation/rescored_crossval_summary.json`](data/evaluation/rescored_crossval_summary.json):
**all 175 reviews × 6 prompts** (`gpt-4o-mini`, zero-shot, 1,050 calls
generated 2026-10-16), scored leave-one-prompt-out -- the tested prompt is
never scored against labels it generated. **Label type: LLM-generated silver
labels.** This supersedes an earlier 17-review re-scoring whose slice turned
out to be single-source (all Reddit).

| Prompt | label rows | unique reviews | Theme F1 | Sentiment agr. | Risk agr. |
|---|---|---|---|---|---|
| v1.0 Zero-shot Basic | 525 | 175 | 8.7% | 77.1% | 82.5% |
| v2.0 Role Enhanced | 350 | 175 | **89.9%** | 83.1% | **89.4%** |
| v3.0 Detailed + examples | 350 | 175 | 89.4% | 84.6% | 88.9% |
| v4.0 Chain of Thought | 525 | 175 | 8.1% | 67.8% | 78.9% |
| v5.0 Structured Output | 525 | 175 | 87.8% | 68.2% | 86.7% |
| v6.0 Detailed Analysis | 350 | 175 | 83.5% | 73.4% | 85.1% |

v2.0 and v3.0 are the same prompt at k_shot=0 (v3's few-shot examples are
unused there); their 0.5 pp gap is sampling noise.

Theme F1 is micro-averaged over the fixed ten-label taxonomy. Majority-label
baselines on the same 525-row reference set -- always predicting the single
most common reference label -- match 34.9% of sentiment labels exactly, 56.0%
of risk labels, and score 46.4% theme F1 (predicting the modal theme set).
v2/v3 clear the risk baseline by ~33 pp; v1/v4 sit far below even the
constant theme baseline, which is the vocabulary mismatch made measurable.

## Evaluation limitations (read before citing anything)

- **These are not accuracy numbers.** Reference labels came from the same
  LLM family as the tested prompts. Agreement between similar LLM prompts is
  structurally optimistic.
- **n=175 reviews, three sources** -- but percentages still carry roughly
  ±7 pp confidence intervals, and agreement with an LLM labeler is not
  human ground truth.
- **The original "94.3% F1 / 98% / 100%" headline result was self-testing
  contamination** (v5 scored against v5's own labels) and is retained only as
  a measurement-error case study.
- **v1/v4's near-zero theme F1 is mostly vocabulary mismatch** (their prompts
  don't constrain themes to the fixed taxonomy), not sentiment failure -- the
  collapse held on the full corpus.
- "Retention risk" is an **LLM-generated classification of review text**, not
  observed attrition and not a validated prediction.
- `confidence` fields in label files are hard-coded constants, not
  calibrated scores.
- Different runs sample differently (temperature 0.3); re-running would
  move numbers by points, not reorder the table.

## Installation

Requires **Python 3.11** (the pinned numpy/scipy builds don't support 3.13+).

```bash
git clone https://github.com/oleeveeuh/ReviewInsightAI.git
cd extern

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt            # core (offline features)
pip install -r requirements-dev.txt        # pytest, httpx, ruff
# optional: pip install -r requirements-optional.txt   # LLM, dashboard, etc.

cp .env.example .env                       # optional; only LLM features need a key
```

Dependencies are split: `requirements.txt` (core, offline),
`requirements-optional.txt` (OpenAI + LangChain for the primary agent,
Streamlit/Plotly, sentence-transformers, scraping, notebooks),
`requirements-dev.txt` (test/lint tooling plus the same LangChain pins, so
the offline fake-model agent tests run in dev environments).

## Offline quick start (no API key)

```bash
python examples/offline_demo.py
```

This runs the full pipeline on the synthetic fixtures: inter-prompt agreement
across the silver-label fixture, TF-IDF context retrieval, and memory +
KL-divergence drift detection.

Other offline commands:

```bash
python src/processing/merge_sources.py      # rebuild merged corpus from fixtures
python src/processing/validate_data.py      # run data validation checks
python src/agent/embeddings.py              # TF-IDF retrieval demo
python scripts/rescore_crossval.py          # re-score saved predictions (needs data_local/)
```

## Optional: OpenAI-enabled usage

```bash
export OPENAI_API_KEY=sk-...                # or put it in .env

# Label reviews with a chosen prompt version (costs API money)
python run_experiments.py --generate-silver --prompt v5 --samples 20

# Leave-one-prompt-out cross-prompt evaluation
python evaluate_crossval.py

# Primary agent (LangChain loop) on one review
python -m src.agent.react_agent

# Same review through the plan-once baseline engine
python -m src.agent.controller
```

Every evaluation result records prompt version, model, timestamp, split
method, and label source; dry-run mode produces no metrics by design.

## API and dashboard

```bash
# API (works without a key; /analyze needs one at request time)
uvicorn api.main:app --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/analyze \
     -H 'Content-Type: application/json' \
     -d '{"text": "Mandatory overtime every week is exhausting"}'
```

Endpoints: `POST /analyze`, `GET /memory/stats`, `GET /tools`,
`GET /health`, `GET /docs` (Swagger). CORS origins are configured via the
`ALLOWED_ORIGINS` env var (empty = no cross-origin browser access). More:
[api/README.md](api/README.md).

```bash
# Dashboard (requires requirements-optional.txt)
pip install -r requirements-optional.txt
streamlit run dashboard/app.py
```

The dashboard has two data layers: headline KPIs, the source trend, and the
theme chart render from
[`dashboard/real_aggregates.json`](dashboard/real_aggregates.json) -- frozen
aggregates of the real 175-review corpus (counts only, no review text) --
while the remaining tabs bootstrap a fixtures-built DuckDB on first run
(`python src/pipelines/build_database.py`; `dashboard/prepare_database.py`
never touches a real-corpus database). Everything works without an API key
except the Analyze tab.

## Tests and verification

```bash
pytest                          # 57 offline tests; no API key, no network
bash scripts/verify.sh          # ruff + pytest + offline end-to-end demo
ruff check .                    # static checks (config in pyproject.toml)
```

CI (GitHub Actions) runs the same three steps on Python 3.11 for every push.
Tests specifically guard the evaluation-integrity properties: a prompt is
never scored against its own labels, duplicate reviews cannot inflate counts,
dry-run results never carry metrics, and SQL search is parameterized.

## Repository structure

```
ReviewInsightAI/
├── api/                    # FastAPI service
├── dashboard/              # Streamlit dashboard
├── docs/                   # evaluation + silver-label methodology
├── examples/               # offline end-to-end demo
├── scripts/                # rescore, transcripts, sentiment, verify.sh
├── src/
│   ├── agent/              # controller, tools, memory, drift, vector store
│   ├── analysis/           # batch LLM processing (optional deps)
│   ├── database/           # DuckDB manager
│   ├── evaluation/         # prompt evaluation harness
│   ├── labeling/           # human/silver labeling CLIs
│   ├── pipelines/          # database build
│   ├── processing/         # merge + validate
│   ├── prompts/            # 6 prompt templates
│   └── scraping/           # Pushshift scraper (defunct API) + manual entry
├── tests/                  # offline pytest suite
├── data/                   # synthetic fixtures + committed evaluation summary
├── data_local/             # real corpus, gitignored, never redistributed
├── DATASET_CARD.md
└── requirements*.txt
```

## Security, privacy, ethics, licensing

- **Code**: MIT ([LICENSE](LICENSE)). **The MIT license does not cover the
  third-party review/transcript content** described in [DATASET_CARD.md](DATASET_CARD.md);
  no right to redistribute that content is claimed or granted.
- Credentials live in `.env` (gitignored); `.env.example` documents the
  variables. No secrets have ever been committed.
- API: configurable CORS, bounded request size, sanitized error responses
  (details logged server-side only), parameterized SQL throughout.
- **Prompt-injection surface, stated plainly:** review text -- and the
  retrieved reviews used as model context -- is third-party content
  interpolated directly into prompts, so an instruction embedded in a review
  can steer the model's structured output. The blast radius is bounded by
  design: the deployed apps are read-only, the agent's tools have no side
  effects beyond a deterministic theme-frequency check, and no model output
  is ever executed. Treat all outputs as untrusted text.
- Glassdoor/Reddit/YouTube content carries platform-specific terms and
  creator rights; this repo therefore ships synthetic fixtures only.
- **Retention-risk output is an LLM classification of text**, not a
  measurement of any real person. Don't use it for decisions about people.

## Known limitations and future work

- No human-labeled ground truth (the human-labeling CLI exists but was never
  run) -- until then, "accuracy" claims are impossible by construction.
- Silver-label evaluation now spans the full 175-review corpus; the next
  step is a human-labeled sample and confidence intervals per metric.
- The Pushshift Reddit scraper is defunct; Reddit collection would need a
  redesign against the official API.
- The primary agent's loop is verified offline with a scripted fake chat
  model (tests/test_react_agent.py), by a live spot-check (the model chains
  retrieval → sentiment → anomaly detection, feeding observations forward),
  and by a full end-to-end run over the local 175-review corpus with real
  API calls and retrieval over that corpus (175/175 succeeded; agreement
  with the silver labels is silver-vs-silver -- both sides are
  LLM-generated -- not accuracy). The baseline plan-once engine
  does not re-plan from tool observations by design (that is what the
  comparison isolates).
- Retrieval is TF-IDF lexical similarity by default; semantic retrieval needs
  the optional sentence-transformers backend and locally-built artifacts.
- Two agent engines remain in the tree on purpose: the primary LangChain
  loop and the plan-once baseline it is benchmarked against (compare_agents.py);
  they share one ToolRegistry and one result schema. Both engines have run
  the full local corpus as batch jobs (175 reviews each, real API calls,
  retrieval over the real corpus; scripts/run_agent_batch.py,
  scripts/run_baseline_batch.py): silver-label agreement differs by ~2 pp
  across every metric while the loop costs 2.4× the baseline's median
  latency, and the two engines agree with each other (93.5% sentiment,
  91.7% risk) more than either agrees with the labels -- the comparison
  isolates orchestration behavior, not label quality. All of it is
  silver-vs-silver: same model on both sides.

## Alignment extension: DPO on silver preferences

Beyond prompting, the repo includes a **preference-alignment training loop**:
the 525 cross-prompt silver labels are converted into 137 constructed
preference pairs (consensus label set = *chosen*, outlier = *rejected*;
38 unanimous reviews skipped), split 110/27 **by review ID**, and used to
fine-tune **Qwen2.5-0.5B-Instruct** locally on Apple Silicon with LoRA-DPO
(direct preference optimization -- the model learns from chosen/rejected
pairs instead of a reward model; LoRA trains a small adapter, not the base
weights). Evaluation
measures agreement shift (base vs. tuned) on the held-out 27 pairs with the
same metrics as the prompt harness.

It is **DPO on silver preferences -- not RLHF and not human-preference
alignment** (no reward model, no human preference data). Measured on the
held-out split (27 pairs): risk-class agreement 40.7% → 74.1%, sentiment
agreement unchanged, theme F1 within noise -- agreement with an LLM consensus
labeler, not accuracy. Method, results, commands, and limitations:
[docs/ALIGNMENT.md](docs/ALIGNMENT.md). Training
dependencies are isolated in `requirements-training.txt` (separate venv,
never needed for the core offline stack or CI).
