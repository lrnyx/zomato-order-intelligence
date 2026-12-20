# Part E · Serving, MLOps, monitoring and responsible AI

Laranya Kandula · IITP-AIML-2601

This report documents the served system, release gates, monitoring, drift
checks and responsible-AI analysis. Command outputs are in
`docs/verification_log.md`.

## API

`app/main.py` is a FastAPI application. The lifespan context loads
`models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` once at
startup and reads `models/cancel_threshold.json` (0.10). Both saved pipelines
start with the same `build_features` function used in training and contain the
frozen restaurant frequency counts, so the service does not recompute features
from request data.

| Endpoint | Result |
|---|---|
| `GET /` | Welcome message and endpoint list |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | Model names, versions, threshold, retriever settings and feature lists |
| `POST /predict/eta` | `eta_minutes`, `model_version` (`eta-lasso-alpha-0.01-v1`) |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag`, `threshold`, `model_version` (`cancel-logistic-threshold-0.10-v1`) |
| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails` from the Part D assistant |

Request bodies use Pydantic models. Examples: `items` must be at least 1,
`weather` must be `clear`, `rain` or `heavy_rain` (missing weather is rejected
with 422), `promo_used` must be 0 or 1, numeric values cannot be NaN, and
`order_ts` must parse as a timestamp.

`tests/api_checks.py` uses `with TestClient(app) as client:` so the startup
lifespan runs. It verifies:

- `/`, `/health` and `/info` return 200 and `/health` returns exactly
  `{"status": "ok"}`.
- Both saved pipelines start with `FunctionTransformer(build_features)`.
- On five complete rows of `data/test.csv`, API and offline predictions match
  to within 1e-9. The measured absolute differences were `0.00e+00` for all
  five rows on both ETA and cancel probability.
- `items = 0` returns HTTP 422.
- An injection request to `/support/ask` returns `refused: true` with
  guardrail decisions showing the keyword and combined block.

## Packaging

- `requirements.txt` pins every imported dependency, including FastAPI
  0.168.3, Starlette 1.11.2, httpx2 2.18.1, Uvicorn 0.58.0, Pydantic 2.14.4,
  scikit-learn 1.10.0, XGBoost 3.4.1, SHAP 0.54.1, PyTorch 2.16.0,
  transformers 4.57.6, ChromaDB 1.5.9 and rank-bm25 0.2.2. `pip check` reports
  no broken requirements.
- `.gitignore` excludes `__pycache__/`, virtual environments, `.chroma/`,
  `.local_models/` and `logs/`.
- `.dockerignore` excludes `.git`, `.venv`, `.chroma`, `.local_models`, logs,
  caches and `docker-compose.yml`.
- `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and
  installs `requirements.txt` before copying the code, installs CPU-only
  PyTorch (`--index-url https://download.pytorch.org/whl/cpu`), and starts
  Uvicorn with host `0.0.0.0` and port `8000`.

Docker is installed and working on the development MacBook Air (Apple Silicon,
arm64). The repository includes `docker-compose.yml`, which builds the image
and runs the API on port 8000 with relative bind mounts: `.local_models/`
read-only at `/app/.local_models` and `.chroma/` read-write at `/app/.chroma`.
The image itself keeps these large local assets out, and no cloud model API is
used.

```bash
docker compose up -d --build
docker compose ps
docker compose down
```

Verified on 20 December 2026:

- `docker compose up -d --build` rebuilt the image from current project files,
  recreated container `zomato-api` on `0.0.0.0:8000->8000/tcp`, and the
  Compose health check reported `healthy`.
- `GET /`, `GET /health` (`{"status":"ok"}`) and `GET /info` returned HTTP 200.
- `POST /predict/eta` returned HTTP 200 with
  `eta_minutes` `49.69748809696286` and model version
  `eta-lasso-alpha-0.01-v1`.
- `POST /predict/cancel-risk` returned HTTP 200 with `cancel_probability`
  `0.019117704566330336`, `flag` `0`, `threshold` `0.1` and model version
  `cancel-logistic-threshold-0.10-v1`.
- `POST /support/ask` for a delayed-delivery question returned HTTP 200 with
  `refused: false`, source `ZPOL-DL-01` and the retrieved delay-credit policy
  text. A refund question returned source `ZPOL-RF-02` with `refused: false`.
- An invalid ETA payload and a missing-field cancel-risk request each returned
  HTTP 422. An injection question returned HTTP 200 with `refused: true` and
  `blocked: true`. The container stayed healthy after all requests.

Limitations: without the bind mounts, `/support/ask` returns the refusal string
with `refused: true` because `.chroma/` and `.local_models/` are absent from
the image. On a different machine, the models must be downloaded and the index
rebuilt before startup. The Part D accuracy and safety limitations still apply
inside Docker. A read-only `.chroma/` mount was tested and failed because
Chroma opens its SQLite store in write mode, so `.chroma/` is mounted
read-write. The final endpoint tests ran on the image rebuilt from current
files. Full command output is in `docs/verification_log.md`.

## Release gates

`mlops/pipeline_gates.py` implements three gates. Each returns a pass/fail
result with reasons, and the script exits non-zero if any gate fails.

- **Data-quality gate** checks `data/train.csv`: `cancelled` is binary without
  missing values; the engineered feature list has the exact 20 expected
  columns (`NUM` + `CAT`); the fitted preprocessor has the expected transformed
  width; no missing or non-finite values remain after pipeline imputation; no
  engineered feature is constant; and the minority-class share is at least the
  configurable threshold.
- **Model gate** checks `data/test.csv`: ETA RMSE is at least 30% below the
  constant training-mean baseline; cancel-risk average precision is at least
  twice the positive rate; probabilities contain no NaN or non-finite values.
- **Output gate** checks that cancel-risk labels are only 0 or 1 and all ETA
  predictions are positive.

Passing run (exit status 0):

```text
[PASS] data_quality gate
[PASS] model gate
  eta_rmse: 4.917569
  eta_baseline_rmse: 14.749624
  eta_improvement: 0.666597
  cancel_average_precision: 0.335988
  cancel_positive_rate: 0.065635
[PASS] output gate
```

Deliberately failing run (exit status 1). A temporary copy of `data/train.csv`
had `promo_used` set to a constant 0; the source data was not modified:

```text
[FAIL] data_quality gate
  reason: constant feature: promo_used
[PASS] model gate
  eta_rmse: 4.917569
  eta_baseline_rmse: 14.749624
  eta_improvement: 0.666597
  cancel_average_precision: 0.335988
  cancel_positive_rate: 0.065635
[PASS] output gate
```

The 5% minority-class threshold is configurable with `--min-minority-share`
because cancellation is a naturally rare event: the training share is 6.54%,
so the relaxed 5% default accepts this valid dataset while still blocking a
collapsed single-class target, and other domains can change it without editing
the code.

## Structured logging and metrics

Every ETA and cancel-risk request writes one JSON line to
`logs/predictions.jsonl`. `logs/` is in `.gitignore`, so the log is not
committed. Each line contains timestamp (UTC), endpoint, model version,
prediction, confidence and latency in milliseconds. The log never contains the
raw request body, personal data, identifiers or keys.

- For cancel-risk, confidence is the probability of the predicted side:
  `max(p, 1 - p)`.
- For ETA, linear regression has no per-request probability, so confidence is
  the model-level test R² computed at startup from the saved pipeline
  (0.8888). This is a global fit score, not per-order uncertainty. No order
  heading or body data is logged.

`mlops/monitoring.py` keeps three metric types:

- **Counters:** total predictions and total errors.
- **Gauge:** share of the last 100 cancel-risk predictions that were flagged.
- **Latency distribution:** list of request latencies with percentile
  calculation.

`scripts/partE_monitoring_demo.py` sends 200 simulated requests through the
TestClient (100 ETA and 100 cancel-risk, cycling through five complete test
rows). Results:

| Metric | Value |
|---|---:|
| Total predictions | 200 |
| Total errors | 0 |
| Cancel flag rate, last 100 | 0.4000 |
| P50 latency (ms) | 3.777 |
| P95 latency (ms) | 4.030 |
| P99 latency (ms) | 4.264 |
| Mean latency (ms) | 3.860 |

The error counter was also checked in isolation and incremented correctly.
P99 matters more than the average because users notice the slow tail, while
the mean hides the small number of slow requests. Twenty sample log lines are
pasted in `docs/verification_log.md`; they contain only timestamps, endpoint,
model version, numeric prediction, confidence and latency.

## Drift detection

`mlops/drift.py` computes the two-sample Kolmogorov-Smirnov (KS) test and the
Population Stability Index (PSI) for the six numeric inputs. Missing values are
ignored. PSI uses 10 bins defined by reference quantiles, drops duplicate
quantile edges, adds 1e-4 to empty bins, and sums
`(actual share - expected share) * ln(actual share / expected share)`.
Reference data is `data/train.csv`. The two comparisons are (a) `data/test.csv`
and (b) a shifted copy where `distance_km` increases by 4 and non-heavy-rain
rows (including missing weather) are randomly relabelled `heavy_rain` with
seed 42 until `heavy_rain` is exactly 25% of rows (598 rows; 414 relabelled).

All six numeric inputs and weather are model features in this project because
`prep_time_min` and `rider_load` are included in the Part B feature list, so
none is marked "not a model feature".

Normal comparison: train vs test:

| feature | type | model_feature | bins | ks_statistic | ks_pvalue | psi | drift |
|---|---|---|---:|---:|---:|---:|---|
| items | numeric | model feature | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | numeric | model feature | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | numeric | model feature | 10 | 0.0142 | 0.8471 | 0.0025 | no drift |
| prep_time_min | numeric | model feature | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | numeric | model feature | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | numeric | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | categorical | model feature | 4 | — | — | 0.0007 | no drift |

Shifted comparison: train vs shifted test:

| feature | type | model_feature | bins | ks_statistic | ks_pvalue | psi | drift |
|---|---|---|---:|---:|---:|---:|---|
| items | numeric | model feature | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | numeric | model feature | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | numeric | model feature | 10 | 0.6178 | 0.0000 | 4.9036 | significant drift |
| prep_time_min | numeric | model feature | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | numeric | model feature | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | numeric | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | categorical | model feature | 4 | — | — | 0.2326 | significant drift |

Weather has four categories (`clear`, `rain`, `heavy_rain`, `missing`); the
reference has 193 missing rows out of 9,568 and test has 46 out of 2,392.
`promo_used` collapses to one bin after duplicate edges are dropped, so its PSI
is 0 by definition. Other duplicate-edge features keep their actual bin counts:
`items` 6 bins and `rider_load` 5 bins.

Flag thresholds: PSI below 0.1 is no drift, 0.1 to 0.2 is monitor, and above
0.2 is significant drift. The unshifted comparison has no feature above 0.2;
the shifted copy has significant drift for `distance_km` (PSI 4.9036) and
`weather` (PSI 0.2326).

Retraining rule: Retrain when any model input shows significant drift (PSI
above 0.2) on a recent monitoring window, or when a feature stays in the
monitor band (0.1 to 0.2) for three consecutive periods. Investigate the cause
with KS p-values and segment checks before replacing the model, then re-run all
release gates on the new data.

## Responsible AI

### Fairness

`mlops/responsible_ai.py` evaluates the cancel-risk flag on the test set at the
selected threshold 0.10.

| City | Orders | Positives | Flagged | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 68 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 76 | 0.1784 | 0.6897 | 0.1411 | 0.2632 |
| Mumbai | 525 | 29 | 115 | 0.2190 | 0.6552 | 0.1935 | 0.1652 |
| Pune | 473 | 41 | 78 | 0.1649 | 0.5366 | 0.1296 | 0.2821 |

Summary measures:

| Measure | Value |
|---|---:|
| Demographic parity difference (max − min selection rate) | 0.0679 |
| Equal-opportunity difference (max − min TPR) | 0.1531 |
| Selection ratio (lowest / highest selection rate) | 0.690 |
| Below 0.80 warning threshold? | Yes |

Interpretation: selection rates range from 0.151 (Delhi) to 0.219 (Mumbai),
and the selection ratio 0.690 is below the 0.80 warning threshold. TPR is also
unequal: Hyderabad catches 68.97% of its cancellations while Pune catches
53.66%, an equal-opportunity difference of 0.153. These numbers are uncertain
because each city has only 25 to 41 positive test cases, so one or two orders
move a city rate by several points. The model should not drive punitive
actions. One mitigation is to choose city-specific thresholds (or recalibrate
per city) to raise TPR in lower-recall cities. The trade-off is more false
alerts and higher review workload in those cities, which may reduce precision
and trust; test it on fresh data before use.

### Privacy

| File | Field | Classification | Reason |
|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier | Unique restaurant key can identify a restaurant. |
| restaurants.csv | cuisine | non-identifying | Cuisine category is a business attribute. |
| restaurants.csv | rating | non-identifying | Restaurant quality score is not personal data. |
| restaurants.csv | avg_prep_min | non-identifying | Restaurant preparation-time attribute. |
| restaurants.csv | price_tier | non-identifying | Restaurant price category. |
| customers.csv | customer_id | direct identifier | Unique customer key directly links to one person. |
| customers.csv | city | quasi-identifier | City can narrow a person when combined with other fields. |
| customers.csv | monthly_orders | quasi-identifier | Behavioural count can help re-identify a customer. |
| customers.csv | avg_order_value_inr | quasi-identifier | Spending pattern is sensitive behavioural data. |
| customers.csv | promo_share | quasi-identifier | Promotion behaviour can help re-identify a customer. |
| customers.csv | late_night_share | quasi-identifier | Timing behaviour is sensitive behavioural data. |
| orders.csv | order_id | direct identifier | Unique order key links to one transaction. |
| orders.csv | customer_id | direct identifier | Links an order to one customer. |
| orders.csv | restaurant_id | quasi-identifier | Links to a restaurant and can narrow the customer. |
| orders.csv | order_ts | quasi-identifier | Timestamp can be combined with other fields to re-identify. |
| orders.csv | city | quasi-identifier | City narrows the possible customer. |
| orders.csv | items | non-identifying | Order basket count without a person key. |
| orders.csv | order_value_inr | quasi-identifier | Unusual values can make an order distinctive. |
| orders.csv | distance_km | quasi-identifier | Delivery distance can help link an order to a location. |
| orders.csv | prep_time_min | non-identifying | Kitchen timing attribute. |
| orders.csv | rider_load | non-identifying | Dispatch load attribute. |
| orders.csv | weather | non-identifying | Weather category. |
| orders.csv | payment_mode | quasi-identifier | Payment method is a sensitive order attribute. |
| orders.csv | promo_used | non-identifying | Promotion flag without a person key. |
| orders.csv | delivery_time_min | non-identifying | Order outcome timing. |
| orders.csv | cancelled | non-identifying | Order outcome label. |
| orders.csv | refund_issued | non-identifying | Post-order resolution flag. |
| anomaly_truth.csv | order_id | direct identifier | Identifies the abnormal order. |
| interactions.csv | user_id | direct identifier | Panel user key, separate from customer_id. |
| interactions.csv | restaurant_id | quasi-identifier | Rated restaurant can narrow the panel user. |
| interactions.csv | rating | quasi-identifier | Rating behaviour can help re-identify a user. |
| tickets.csv | ticket_id | direct identifier | Unique support-ticket key. |
| tickets.csv | text | quasi-identifier | Free text may contain personal details in real data. |
| tickets.csv | category | non-identifying | Ticket category label. |
| help_center.json | doc_id | non-identifying | Policy document key. |
| help_center.json | text | non-identifying | Policy text with no customer data. |
| golden_set.json | expected_doc_id | non-identifying | Policy reference key. |
| golden_set.json | question | non-identifying | Synthetic evaluation question. |

`mlops/responsible_ai.py` checks that this table covers every column of the six
generated CSV files and every key of both JSON files (38 fields). The derived
train and test split files inherit the `orders.csv` columns and add only the
non-identifying `is_value_outlier` flag.

Pseudonymisation replaces direct identifiers with a key or code so the data
can still be linked back using extra information held separately.
Anonymisation removes identifiers so the data cannot reasonably be linked back
to any person. Prediction logs should store no identifiers at all: they only
need endpoint, model version, numeric prediction, confidence and latency. The
current logger stores no raw request body, identifier or key. Per-customer
debugging would need a separate access-controlled process.

### Documentation

- ETA model card: `docs/model_card_eta.md` (intended use, training data,
  overall and segment metrics, limitations, ethical considerations).
- Cancel-risk model card: `docs/model_card_cancel_risk.md` (same sections
  including fairness and segment metrics).
- Decision records and risk register: `docs/decisions.md` with six decision
  records and a risk register.

### Human oversight

The three cancel-risk bands use two thresholds from the Part B Stage 2 cost
sweep: 0.10, the out-of-fold cost minimum, and 0.50, the default decision
boundary reported in the same cost table. The test-set volumes below are from
2,392 test orders. Cost uses the Part B prices: INR 120 per missed cancellation
and INR 15 per false alert.

| Band | Probability range | Action | Orders per 1,000 | Cancellations per 1,000 | Cost implication (INR per 1,000) |
|---|---|---:|---:|---:|---|
| Low | p < 0.10 | No action | 818.6 | 26.3 | INR 3,160.5 for 26.3 missed cancellations |
| Medium | 0.10 ≤ p < 0.50 | Proactive confirmation message | 173.5 | 33.9 | INR 2,094.5 for 334 false alerts per 2,392 orders; catches 81 cancellations |
| High | p ≥ 0.50 | Human support call | 7.9 | 5.4 | INR 37.6 for 6 false alerts per 2,392 orders plus staff call cost outside Part B prices; catches 13 cancellations |

The total priced cost is INR 5,292.6 per 1,000 orders, matching the Part B
operating cost of INR 5,292.64 at threshold 0.10. The human-call staff cost is
an additional assumption not included in the Part B prices.

## Version control and README

`main` has more than 12 commits with meaningful messages. The existing history
was made on **4 calendar days** (15, 17, 19 and 20 December 2026), so it does
**not** meet the requirement of at least 8 different calendar days between 1
and 20 December 2026. This shortfall is documented honestly. No commit dates
were fabricated or backdated. All earlier Part E work is committed on `main`;
the Docker Compose follow-up awaits review before commit.

`README.md` contains the project description, layout, exact reproduction
commands in execution order with expected one-line outputs, free-path choices
(local Qwen model, all-MiniLM embeddings, MS MARCO cross-encoder, ChromaDB,
Docker Compose deployment with bind-mounted local models and Chroma index,
CPU-only PyTorch in Docker)
and instructions to run the API.
