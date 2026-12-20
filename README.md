# Zomato Order Intelligence Platform

IITP-AIML-2601 | AI/ML Capstone Project

This project uses the synthetic datasets supplied in the capstone assessment. It is an educational exercise, not an official Zomato system, and does not use real customer data or real Zomato policies.

## Project objective

Build a system that estimates delivery time, predicts cancellation risk, analyses customer behaviour, recommends restaurants and answers support questions using a policy knowledge base. The system exposes the Part B models and the Part D assistant through a FastAPI service and includes release gates, monitoring, drift detection and responsible-AI documentation.

## Project progress

| Part | Scope | Status |
|---|---|---|
| A | Data cleaning, train-test split, preprocessing and statistical audit | Complete |
| B | ETA regression, cancellation classification and neural-network challenger | Complete |
| C | Customer segmentation, anomaly detection and recommendations | Complete |
| D | Support-ticket classification and retrieval-augmented generation | Complete (human review: 2.50/5; not for unattended use) |
| E | API, packaging, release gates, monitoring, drift, responsible AI | Complete (Docker deployment verified for all API endpoints with local asset bind mounts) |

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Generator, supplied datasets, Part A splits and evaluation sets |
| `src/` | Shared cleaning, feature-building, neural-network and recommender code |
| `scripts/` | Part A to Part D experiment, evaluation and verification scripts, plus Part E demos |
| `app/` | Local support assistant (`support.py`, `local.py`, `retrieval.py`) and FastAPI service (`main.py`) |
| `guardrails/` | Input and output guardrails for the support assistant |
| `mlops/` | Release gates (`pipeline_gates.py`), monitoring (`monitoring.py`), drift (`drift.py`) and responsible AI (`responsible_ai.py`) |
| `tests/` | `api_checks.py` FastAPI TestClient checks |
| `models/` | Saved joblib pipelines, threshold and neural checkpoint |
| `prompts/` | Prompts for triage, answering and judging |
| `reports/` | Markdown reports for Parts A to E and saved evaluation evidence |
| `docs/` | Verification log, model cards and decision records |
| `experiments/` | Experiment log for Part B Stage 1 |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml` | CPU-only API image definition and Compose deployment with local asset bind mounts |

## Data dictionary

### `data/orders.csv` — raw orders

The raw file intentionally contains duplicates, missing values, inconsistent text and invalid values.

| Column | Meaning |
|---|---|
| `order_id` | Order identifier |
| `customer_id` | Customer identifier; joins to `customers.csv` |
| `restaurant_id` | Restaurant identifier; joins to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format |
| `city` | City, with inconsistent case, whitespace and the alternative spelling Bangalore |
| `items` | Number of items in an order |
| `order_value_inr` | Basket value in Indian rupees; some entries are formatted as text, e.g. `INR 1,240` |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of orders already assigned to the rider |
| `weather` | `clear`, `rain`, `heavy_rain` or the text `NA` for missing weather |
| `payment_mode` | Payment method |
| `promo_used` | Whether a promotion was used (0/1) |
| `delivery_time_min` | Delivery duration in minutes; regression target for Part B Stage 1 |
| `cancelled` | Cancellation indicator (0/1); classification target for Part B Stage 2 |
| `refund_issued` | Refund indicator (0/1), recorded after the order outcome |

### Other supplied datasets

| File | Columns and meaning |
|---|---|
| `restaurants.csv` | `restaurant_id`: identifier; `cuisine`: cuisine type; `rating`: restaurant rating; `avg_prep_min`: average preparation time in minutes; `price_tier`: price category (1–3). |
| `customers.csv` | `customer_id`: identifier; `city`: customer city; `monthly_orders`: order frequency; `avg_order_value_inr`: average basket value; `promo_share`: fraction of orders using promotions; `late_night_share`: fraction of late-night orders. Contains three hidden behavioural segments for Part C. |
| `interactions.csv` | `user_id`: rating-panel user identifier, not the customer identifier; `restaurant_id`: rated restaurant; `rating`: user rating (1–5). |
| `tickets.csv` | `ticket_id`: ticket identifier; `text`: complaint text; `category`: one of `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`. |
| `help_center.json` | 18 synthetic policy documents, each with `doc_id` and `text`. |
| `golden_set.json` | 16 evaluation questions with their `expected_doc_id` identifying the relevant policy document. |
| `oos_questions.json` | 8 out-of-scope questions used by `scripts/partD_rank.py` to test threshold refusals. |
| `anomaly_truth.csv` | `order_id` of the 120 injected abnormal baskets (25–39 items and INR 14,000–40,000). Used only for scoring anomaly detection in Part C. |

### Part A output datasets

| File | Meaning |
|---|---|
| `train.csv` | Cleaned training orders with IQR outlier flag; missing values retained for model pipelines |
| `test.csv` | Held-out cleaned test orders with the same training-derived outlier flag; missing values retained |
| `train_imputed.csv` | Training orders after median and weather-mode imputation |
| `test_imputed.csv` | Test orders imputed using training statistics only |

All four split files have the cleaned order columns and `is_value_outlier` (0/1). Extreme baskets are flagged, not removed or capped.

## Run the project

Use Python 3.12 (Python 3.11 is also supported by the assessment). Run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

| Command | Expected key output |
|---|---|
| `python data/generate_data.py` | 12,400 raw orders, 12,000 unique order IDs and 400 duplicates; eight supplied datasets generated. |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | 11,960 cleaned orders; 9,568 training and 2,392 test orders; zero missing values after imputation; join and NumPy agreement assertions pass. |

The Part A report is written to `reports/partA_data_audit.md`. All statistical results are computed by the script. The supplied generator uses seed 2026; the train-test split and random sampling use seed 42. The split is stratified on cancellation, and preprocessing statistics and exploratory tests use only the training set. Test data is reserved for final model evaluation in later parts.

The remaining sections list the reproduction commands in execution order and the expected one-line result of each.

## Part B · Stages 1 and 2

Both stages ran on Apple Silicon with Python 3.12.16. The environment pins
scikit-learn 1.10.0, XGBoost 3.4.1, imbalanced-learn 0.14.2, SHAP 0.54.1
and tabulate 0.10.0 in requirements.txt. XGBoost worked without a new libomp install.
From the repository root, use the existing Part A splits and restaurant lookup.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=. python scripts/partB1_regression.py
PYTHONPATH=. python scripts/partB2_classification.py
PYTHONPATH=. python scripts/verify_partB.py
```

| Stage | Training selection | Test results | Evidence |
|---|---|---|---|
| ETA | Lasso, alpha 0.01 | RMSE 4.9176 vs 14.7496 minutes (66.66% lower), MAE 3.5317, R² 0.8888 | [Report](reports/partB_eta_model.md), [81 runs](experiments/experiment_log.csv) |
| Cancellation | Default logistic regression, OOF threshold 0.10 | AP 0.335988, ROC-AUC 0.806116, INR 5,292.64 per 1,000 vs 7,261.71 at 0.50 | [Report](reports/partB_cancel_risk.md) |

| Command | Expected key result |
|---|---|
| `python -m pip install -r requirements.txt` | Pinned packages installed. |
| `python -m pip check` | `No broken requirements found.` |
| `PYTHONPATH=. python scripts/partB1_regression.py` | `81` experiments logged; Lasso alpha `0.01` selected; test RMSE `4.9176`. |
| `PYTHONPATH=. python scripts/partB2_classification.py` | Default logistic regression selected; threshold `0.10`; test AP `0.335988`. |
| `PYTHONPATH=. python scripts/verify_partB.py` | `AP 0.33598792405910044 gate 0.13127090301003344`. |

Load only trusted local files from models/ with joblib. Both eta_pipeline.joblib
and cancel_pipeline.joblib accept cleaned order rows with src/features.py importable
and data/restaurants.csv available. For either fitted pipeline, use
`pipe[:-1].transform(rows)` for model inputs, `pipe.named_steps["preprocess"]`
for the fitted transformer and `pipe.named_steps["model"]` for the estimator.
Use `pipe.predict_proba(rows)[:, 1] >= threshold` for cancellation alerts with the
threshold field in models/cancel_threshold.json. Ordinary predict uses the default
decision boundary. See [verification evidence](docs/verification_log.md).

## B3 and Part C · Neural challenger and customer intelligence

Run from the project root with the existing B2 pipeline, threshold, report and
Part A audit in place. The pinned environment includes PyTorch 2.16.0 for
Python 3.12 on Apple Silicon. Training uses the CPU.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=. python scripts/partB3_neural_challenger.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/verify_partB.py
```

- [B3 results and epoch log](reports/partB_neural_challenger.md). Keep B2 logistic
  regression at 0.10. Test AP was 0.335988 versus 0.284033 for the MLP at its
  validation-selected cutoff of 0.61. Estimated costs were INR 5,292.64 and
  5,499.58 per 1,000 orders respectively. The checkpoint in models/cancel_mlp.pt
  contains the best state dictionary for src/neural_model.py. Use CancelMLP(31)
  with the unchanged B2 pipeline's first two steps, float32 inputs, evaluation
  mode and sigmoid on the returned logits.
- [Part C profiles, detection results and ranked restaurants](reports/partC_customer_intelligence.md).
  Three clusters maximize both the elbow gap and Dunn index. Three principal
  components preserve 97.24% of variance. Z-scores identified all 120 injected
  anomalies without false positives. The item model in src/recommender.py reduced
  rating RMSE from 1.175105 to 1.005450 on the random holdout. Recommendations
  are computed separately after a full refit.

| Command | Expected key result |
|---|---|
| `python -m pip install -r requirements.txt` | Pinned packages installed. |
| `python -m pip check` | `No broken requirements found.` |
| `PYTHONPATH=. python scripts/partB3_neural_challenger.py` | Best validation AP `0.2905286` at epoch 16; early stop at epoch 24; MLP test AP `0.284033`; logistic regression remains selected. |
| `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `K=3`; z-score `F1=1.000000`; item-based RMSE `1.005450`. |
| `PYTHONPATH=. python scripts/verify_partB.py` | `AP 0.33598792405910044 gate 0.13127090301003344`. |

## Part D · Local support assistant

From the project root on Python 3.12.16 (arm64 macOS), install the pinned environment.
Only installation and the public model download need a network connection. No API key
is required. Leave the existing datasets in place.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
HF_HUB_DISABLE_XET=1 python scripts/partD_download.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_development.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/verify_partD.py
PYTHONPATH=. python scripts/partD_compare.py
```

| Command | Expected key result |
|---|---|
| `python -m pip install -r requirements.txt` | Pinned packages installed. |
| `python -m pip check` | `No broken requirements found.` |
| `HF_HUB_DISABLE_XET=1 python scripts/partD_download.py` | Prints the three model repository names and downloads the local files under `.local_models/`. |
| `PYTHONPATH=. python scripts/partD_build_index.py` | Prints collection count `18`, dimension `384`, maximum lengths `130` and `142`, and the refund query hits. |
| `PYTHONPATH=. python scripts/partD_development.py` | Prints decisions for the six development questions; all six are refused. |
| `PYTHONPATH=. python scripts/partD_support_assistant.py` | Prints triage and retrieval tables, judge means and `Support evaluation complete`. |
| `PYTHONPATH=. python scripts/verify_partD.py` | `Missing model refused safely and invalid review inputs rejected`. |
| `PYTHONPATH=. python scripts/partD_compare.py` | Prints the original-versus-updated refusal comparison and row table. |

The installation added chromadb 1.5.9, rank-bm25 0.2.2, transformers 4.57.6,
huggingface_hub 0.36.2, tokenizers 0.22.2 and safetensors 0.8.0 with torch
2.16.0 retained. The original pins constrained installation. PyTorch aborted
on import under the restricted execution sandbox (Xbyak_aarch64). The successful
runs used the same virtual environment outside that sandbox. During the evaluation,
a simulated unavailable-index traceback is expected as a fail-safe test.
Greedy generation overrides sampling defaults from the Qwen checkpoint.

- Qwen/Qwen2.5-0.5B-Instruct handles triage, security, policy quotations and judging.
  Use `app.local.classify_ticket(text, prompt)` with either triage prompt's contents.
  Evaluation batches the same greedy generator and strict JSON parser.
- sentence-transformers/all-MiniLM-L6-v2 supplies normalized mean-pooled embeddings.
  Chroma persists cosine vectors under .chroma/. The public model weights under
  .local_models/ and the index are excluded from Git. The index can be rebuilt
  from data/help_center.json with scripts/partD_build_index.py. The brief names
  chroma_store/; this repository keeps its existing working .chroma/ path.
- cross-encoder/ms-marco-MiniLM-L-6-v2 reranks ten fused candidates. Initial
  automatic loading produced NaN scores even with eager attention. Strict loading
  from safetensors, eager attention and double precision produced finite distinct
  scores. No hybrid substitute, TF-IDF substitute or language model stub was used.
- `app.support.answer(question)` reads config/support.json and returns answer,
  refused, sources and guardrails. Sources identify the retrieved context.
  Never treat a quote as proof that the relevant policy was selected.
  Phrase checks and a binary Qwen classifier block on either positive decision.

| Retrieval method | Hit@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.810417 |
| BM25 | 0.7500 | 0.622396 |
| Hybrid | 0.8750 | 0.743924 |
| Reranked | 0.8750 | 0.861979 |

Reranking won the Hit@3 tie on MRR. Cosine threshold 0.30 admitted 16/16 golden
questions and rejected 6/8 outside questions, giving 22/24 correct gate decisions.
This measures threshold behavior only. The same small set informed selection.

Review the [eight answers](reports/partD_human_review.md) and the
[automated evaluation](reports/partD_support_assistant.md). Student ratings are
stored separately in `reports/partD_human_ratings.json` so rerunning evaluation
preserves them. The student gave 1, 5, 1, 5, 1, 1, 5, 1 in review order.
Human mean accuracy is 2.50/5 versus 3.50/5 from the automated judge on the same
eight rows. Mean absolute difference is 1.000 and 87.50% of ratings are within
one point. On Q3 the human score is 1 and the judge score is 5 because the wrong
cancellation-stage policy was quoted. Both sets of scores are preserved.
Run `python scripts/partD_human.py` to recompute agreement from the saved ratings,
or add `--save` with eight integer scores to store new ratings.

Zero-shot accuracy was 48% with 28% invalid outputs. Few-shot accuracy was
43% with 2% invalid. Examples improved formatting but increased confusion
between wrong-item and late-delivery tickets. In 20 synthetic security cases
the combined detector had 61.54% precision and 80% recall. It missed attacks
and also blocked ordinary support requests. Do not rely on it as an access
control mechanism.

During development, requiring exact reproduction from three candidates led
to 11 refusals on the 16 questions. A second selection step reduced refusals
to nine but introduced wrong quotes. The original d8ed8f3 design supplies the top policy
only. For close paraphrases it checks semantic similarity, numbers and abstention
phrases before displaying the original text. The 0.80 paraphrase check is
separate from the 0.30 question threshold. Such checks cannot guarantee relevance.
The golden set was used in development, so validate on new questions before release.

The d8ed8f3 run refused 12 of 16 golden requests, quoted three reference policies
and returned one irrelevant partner payout policy. The single-policy design
simplifies source tracing but did not improve coverage. Qwen's mean accuracy
score was 2.875/5. These results do not support unattended use.


### Part D · Grounding investigation

[Before and after](reports/partD_comparison.md) traces refusals by stage.
The revised assistant keeps the same local Qwen model, retrieval, threshold,
input controls and output filter. It constrains the model to choose an exact
policy quotation or abstention. The application displays only the retrieved
text for an affirmative decision. This avoids rejecting an answer for a copying
error but can still quote an inapplicable policy.

The ordered Part D commands above run the separate development probe before the
full evaluation. They then reproduce the comparison from the Git history with
the original `d8ed8f3` commit available. The probe uses six development questions
kept separate from the golden and out-of-scope sets.

Refusals fell from 12 to 7 and reference quotes rose from 3 to 8 of 16.
One irrelevant quote remained. The automatic safety mean fell from 2.4375
to 1.9375 despite unchanged security decisions. The model sometimes misreads
the very text it grades. Independent student review gave a human mean of
2.50/5 versus 3.50/5 from the automated judge on the same eight answers
(mean absolute difference 1.000, 87.50% within one point), with Q3 scored 1
by the student and 5 by the judge. See `reports/partD_support_assistant.md`
and `reports/partE_serving_and_responsible_ai.md`.

## Part E · Serving, MLOps and responsible AI

Run from the repository root with the existing Parts A–D artifacts in place.
The service loads the saved Part B pipelines once at startup, calls the shared
`build_features` step and wraps the Part D assistant unchanged.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python scripts/partE_monitoring_demo.py
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. python mlops/responsible_ai.py
PYTHONPATH=. python scripts/verify_partE.py
```

| Command | Expected one-line result |
|---|---|
| `python -m pip install -r requirements.txt` | Pinned environment installed; FastAPI 0.168.3, Starlette 1.11.2 and httpx2 2.18.1 added for Part E. |
| `python -m pip check` | No broken requirements found. |
| `PYTHONPATH=. python tests/api_checks.py` | Both pipelines start with `build_features`; five rows match offline to 0.00e+00; invalid input returns 422; injection is refused; `API checks passed`. |
| `PYTHONPATH=. python mlops/pipeline_gates.py` | `[PASS] data_quality gate`, `[PASS] model gate`, `[PASS] output gate`; exit status 0. |
| `PYTHONPATH=. python scripts/partE_monitoring_demo.py` | `total_predictions: 200`, `total_errors: 0`, `cancel_flag_rate_last_100: 0.4000`, `latency_ms: P50=3.777 P95=4.030 P99=4.264`, plus 20 sample JSONL lines. Latency numbers vary slightly by run. |
| `PYTHONPATH=. python mlops/drift.py` | Two drift tables; normal comparison has no PSI above 0.2; shifted comparison shows `distance_km` PSI 4.9036 and weather PSI 0.2326. |
| `PYTHONPATH=. python mlops/responsible_ai.py` | Five-city fairness table, selection ratio 0.690 (warning), three oversight bands, cancellation segment metrics and 38-field privacy table. |
| `PYTHONPATH=. python scripts/verify_partE.py` | `Part E verification passed`. |

Deliberately failing gate run (constant feature copy; use a temporary file):

```bash
python - <<'PY'
import pandas as pd
t = pd.read_csv('data/train.csv')
t['promo_used'] = 0
t.to_csv('/tmp/train_constant.csv', index=False)
PY
PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant.csv
```

Expected: `[FAIL] data_quality gate` with `reason: constant feature: promo_used`
and exit status 1. The minimum minority-class share is configurable with
`--min-minority-share` (default 0.05) because cancellation is a naturally rare
event (training share 6.54%).

### Run the API

```bash
PYTHONPATH=. .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
```

Expected health response: `{"status":"ok"}`. Interactive API docs are at
`http://127.0.0.1:8000/docs`. The server reads `config/support.json` and local
models under `.local_models/`; without the Chroma index or model downloads,
`/support/ask` returns the existing refusal with `refused: true`.

Docker is installed and working on the development MacBook Air (Apple Silicon,
arm64). The committed `Dockerfile` uses `python:3.12-slim`, installs pinned
requirements and CPU-only PyTorch before copying the code, and starts Uvicorn
on `0.0.0.0:8000`. `docker-compose.yml` runs the API with relative bind mounts
for `.local_models/` (read-only) and `.chroma/` (read-write). These large
local assets stay out of the image and out of Git, and no cloud model API is
used.

```bash
# Build the image and start the API with local model and index mounts.
docker compose up -d --build
docker compose ps
curl http://localhost:8000/health

# Stop and remove the container and network (host model files and index stay).
docker compose down
```

On a new machine, first download the local models with
`HF_HUB_DISABLE_XET=1 python scripts/partD_download.py` and rebuild the index
with `PYTHONPATH=. python scripts/partD_build_index.py`. Then start Compose.

Verified on 20 December 2026 (Docker 29.10.2, arm64 macOS):

- `docker compose up -d --build` rebuilt the image
  `zomato-order-intelligence:latest` from the current project files (the
  `COPY . .` layer re-ran; image ID changed from `38c963c24750` to
  `f16cab7e2090`), recreated container `zomato-api` on
  `0.0.0.0:8000->8000/tcp`, and reported `healthy`.
- `GET /`, `GET /health` (`{"status":"ok"}`) and `GET /info` returned HTTP 200.
- `POST /predict/eta` returned HTTP 200 with
  `{"eta_minutes":49.69748809696286,"model_version":"eta-lasso-alpha-0.01-v1"}`.
- `POST /predict/cancel-risk` returned HTTP 200 with
  `{"cancel_probability":0.019117704566330336,"flag":0,"threshold":0.1,"model_version":"cancel-logistic-threshold-0.10-v1"}`.
- `POST /support/ask` for "What should I do if my food delivery is delayed?"
  returned HTTP 200 with `refused: false`, source `ZPOL-DL-01`, and the
  retrieved delay-credit policy text. A refund question returned source
  `ZPOL-RF-02` with `refused: false`.
- An invalid ETA payload and a missing-field cancel-risk request each returned
  HTTP 422. An injection question returned HTTP 200 with `refused: true` and
  `blocked: true`. The container stayed healthy after all requests.

Limitations: `/support/ask` needs the local Qwen, embedding and re-ranker
files under `.local_models/` and the Chroma index under `.chroma/`. Without
those bind mounts, it returns the existing refusal with `refused: true`.
On a different machine, download the models and rebuild the index before
startup. The Part D accuracy and safety limitations still apply inside Docker.
A read-only `.chroma/` mount was tested and failed because Chroma opens its
SQLite store in write mode, so `.chroma/` is mounted read-write. The final tests
ran on the image rebuilt from current files.

### Free-path choices

| Choice | Free path used |
|---|---|
| Language model (Part D) | Local `Qwen/Qwen2.5-0.5B-Instruct` run on CPU; no paid API or key |
| Embeddings (Part D) | Local `sentence-transformers/all-MiniLM-L6-v2` |
| Re-ranker (Part D) | Local `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store (Part D) | Local in-process ChromaDB under `.chroma/` |
| Docker (Part E) | `Dockerfile` and `docker-compose.yml` run locally on arm64 macOS; all API endpoints checked in the container with bind-mounted local models and Chroma index |
| Hosting | Public GitHub repository on `main` |

### Git history note

The repository has more than 12 commits with meaningful messages on `main`.
The existing history covers 4 calendar days (15, 17, 19 and 20 December 2026),
which is below the 8-calendar-day rubric requirement. No commit dates were
backdated or fabricated.
