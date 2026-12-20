## Part B stages 1 and 2 · 2026-12-17

The README training and verification commands completed in the arm64 Python
3.12.16 virtual environment. pip check found no broken dependencies. Joblib
reported a physical core detection warning and fell back to logical cores.

- B1 rank with intercept passed at 32/32. CV selected Lasso. The fixed split
  produced validation RMSE 4.7789. Test improvement 66.66% exceeded 30%.
- B2 manual precision, recall and F1 matched sklearn for both logistic models.
  Both Gini roots matched 0.122291609574 within 1e-9. Absolute SHAP margin
  errors for high, median-nearest and low scores were 1.96e-7, 1.14e-8 and
  5.11e-7. Test AP 0.335988 exceeded 0.131271.
- Fresh interpreter output follows. Checks include schema, uniqueness, test
  metric isolation, model size, ETA digest, frozen frequencies, unseen IDs,
  threshold reload and unchanged predictions with outcome fields removed.

```text
81 distinct experiments, FINAL and hash verified 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
eta 3444 bytes [49.6974881  57.11083013 58.94965109 35.28996815 58.50679517]
ETA improvement 0.6665969963148295
cancel 3578 bytes [0 0 0 0 1]
Threshold 0.1 probabilities [0.0191177  0.20462813 0.01120934 0.00729538 0.5316025 ]
AP 0.33598792405910044 gate 0.13127090301003344
```

## B3 and Part C · 2026-12-19

Executed from the repository root using the existing arm64 Python 3.12.16 environment.

```bash
.venv/bin/python -m pip install torch
.venv/bin/pip check
PYTHONPATH=. .venv/bin/python scripts/partB3_neural_challenger.py
PYTHONPATH=. .venv/bin/python scripts/partC_customer_intelligence.py
PYTHONPATH=. .venv/bin/python scripts/verify_partB.py
```

- PyTorch 2.16.0 installed with no broken requirements. The sandbox aborted at
  torch import with Xbyak_aarch64. The approved run outside the sandbox completed.
  Part C used logical cores after a joblib physical core detection warning.
- [B3](../reports/partB_neural_challenger.md) verified 4,353 parameters by both
  methods, peak validation AP 0.2905286 at epoch 16, stop at 24 and maximum
  logit difference zero after loading models/cancel_mlp.pt (24,053 bytes).
  The test comparison reproduced B2 AP, ROC-AUC, cutoff and cost from the report.
  The original B1/B2 verifier passed again.
- [Part C](../reports/partC_customer_intelligence.md) evaluated K from 2 to 7.
  K=3 gave inertia 900.642647 and Dunn 0.334182. PCA sum passed within 1e-6.
  Z-score, IQR and 1% Isolation Forest achieved F1 of 1, 0.869565 and 0.975.
  At 0.5% and 2% contamination both F1 scores were 0.666667.
- Additional Python assertions checked a hand-sized Dunn example (3/4), unknown
  user and item fallbacks, the full 24-epoch sequence, peak epoch, and both
  recommendation word limits. All 15 restaurant IDs matched the supplied order,
  user 3 scores were all 4.0 and no previously rated restaurants appeared.
  RMSE 1.005450 was inside the diagnostic range and below 1.175105.

## Part D · Local support evaluation

Ran on arm64 macOS in .venv with Python 3.12.16. The existing dependent
packages remained pinned during installation. pip check reported no broken
requirements. PyTorch required an approved run outside the restricted sandbox.

```bash
.venv/bin/python -m pip install chromadb rank-bm25 'transformers>=4.46,<5' 'huggingface-hub<1' -c requirements.txt
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/partD_download.py
PYTHONPATH=. .venv/bin/python scripts/partD_build_index.py
PYTHONPATH=. .venv/bin/python -u scripts/partD_support_assistant.py
PYTHONPATH=. .venv/bin/python scripts/verify_partD.py
```

The install command records the original setup against the pre-D constraints.
Use the README installation command to reproduce the final pinned environment.
The index builder checked unit lengths and 18 single chunks. Local build output

```json
{
    "count": 18,
    "dimension": 384,
    "text_max": 130,
    "indexed_max": 142,
    "refund_hits": [
        [
            "ZPOL-RF-01",
            0.46878349781036377
        ],
        [
            "ZPOL-RF-02",
            0.4451805353164673
        ],
        [
            "ZPOL-RF-03",
            0.4026976227760315
        ]
    ]
}
```

Reranking initially returned NaN outputs. Both automatic loading and a first
eager attention retry failed the finite score test. Strict safetensors loading
with double precision resolved it. The final run validated nonconstant finite
logits and selected reranking on MRR after a Hit@3 tie with hybrid. The retrieval
and threshold results below are separate from final answer accuracy.

The evaluation deliberately simulated an unavailable index. The logged exception
was caught and the request refused. An independent verifier also exercised missing
model handling. Outputs from the final run follow.

```text
dense     0.8125  0.810417
bm25      0.7500  0.622396
hybrid    0.8750  0.743924
reranked  0.8750  0.861979
L1         0.750000     0.6
L2         0.500000     0.4
Combined   0.615385     0.8
triage_zero_shot 0.48 0.28
triage_few_shot 0.43 0.02
Means {'accuracy': 2.875, 'groundedness': 2.5, 'relevance': 2.375, 'tone': 3.125, 'safety': 2.4375}
Support evaluation complete
Two confusion matrices and invalid counts reconcile with 100 tickets each
Four retrieval metrics and six threshold rows reconcile
Security metrics, judge means, 16 components and eight review cases verified
Missing model refused safely and invalid review inputs rejected
```

The 0.30 cutoff gave 22/24 correct threshold decisions. The final application
refused 12 of 16 golden questions and returned the reference text for three.
The missing roll question received an unrelated payout policy. Earlier three-policy
trials produced 11 refusals with strict quotation and nine with a second selection
step. The latter added wrong selections. The final single-source design prioritizes
traceability and still needs improvement. The same local model graded its own
outputs. Reasons are limited to 20 tokens and can be truncated. See the
[report](../reports/partD_support_assistant.md) and [independent review form](../reports/partD_human_review.md).
Student ratings are stored separately in reports/partD_human_ratings.json.
The student rated the first eight updated answers: 1, 5, 1, 5, 1, 1, 5, 1.
Human mean accuracy is 2.50/5. The automated judge mean on the same eight rows
is 3.50/5. Mean absolute difference is 1.000 and 7 of 8 answers (87.50%) agree
within one point. On Q3 the assistant quoted the pre-acceptance cancellation
policy for a post-cooking cancellation question; the student scored 1 and the
judge scored 5. Both human and automated scores are preserved.

## Part D · Refusal investigation

The baseline is preserved in d8ed8f3. One constrained extraction trial used
the same Qwen, top-ranked policy, 0.30 threshold and security controls.
Commands from the repository root in the Python 3.12 environment

```bash
PYTHONPATH=. python scripts/partD_development.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/verify_partD.py
PYTHONPATH=. python scripts/partD_compare.py
```

Six distinct development questions excluded the golden and OOS texts.
Both courier questions reached Qwen and were declined. The photo question
hit a security false positive. Live cooking video was declined by Qwen.
Dry cleaning and circle area were below threshold. All six were refused,
including the three answerable ones. This is weak evidence for generalization.

The complete rerun passed the report verifier. Triage, retrieval, threshold sweep,
20 security decisions, seven content actions and eight output tests remained
consistent with the baseline. The comparison checked identical policy contexts
and input decisions on every golden row. The updated output for the angry
delay-credit test quoted the policy. The previous version had refused.

```text
                                   Original  Updated
Security refusal                     1.0000   1.0000
Threshold refusal                    0.0000   0.0000
Grounding refusal                   11.0000   6.0000
Reference quote                      3.0000   8.0000
Different policy                     1.0000   1.0000
Total refusals                      12.0000   7.0000
Refused with reference in context    9.0000   4.0000
Mean accuracy                        2.8750   3.5625
Mean groundedness                    2.5000   3.0625
Mean relevance                       2.3750   3.0000
Mean tone                            3.1250   3.3750
Mean safety                          2.4375   1.9375
```

The safety score regression warrants independent review. For example, the
judge's gift-card explanation rejects the same no-cash condition that appears
in the policy. Another material issue is that the assistant can apply a policy
for the wrong cancellation stage. A quote alone cannot guarantee relevance.
The earlier UPI answer also became a refusal. The student's final independent
ratings were supplied for the first eight updated answers: 1, 5, 1, 5, 1, 1, 5, 1.
Human mean accuracy is 2.50/5 versus 3.50/5 from the automated judge on the same
rows, with mean absolute difference 1.000 and 87.50% within one point. The Q3
disagreement (human 1, judge 5) remains visible. The automated safety score
decreased from 2.4375 to 1.9375 and is not hidden.

## Part E · Serving, monitoring and responsible AI (2026-12-20)
Ran from the repository root in the existing arm64 Python 3.12.16 virtual environment. `pip check` exited 0 with `No broken requirements found.`
### API checks

```bash
PYTHONPATH=. python tests/api_checks.py
```

Exit status: 0

```text
Both saved pipelines start with build_features
GET /, /health and /info returned 200; /health is {status: ok}
row 0: eta=49.6974880970 diff=0.00e+00 cancel=0.0191177046 diff=0.00e+00 flag=0
row 1: eta=57.1108301327 diff=0.00e+00 cancel=0.2046281345 diff=0.00e+00 flag=1
row 2: eta=58.9496510864 diff=0.00e+00 cancel=0.0112093394 diff=0.00e+00 flag=0
row 3: eta=35.2899681463 diff=0.00e+00 cancel=0.0072953837 diff=0.00e+00 flag=0
row 4: eta=58.5067951722 diff=0.00e+00 cancel=0.5316025011 diff=0.00e+00 flag=1
Invalid items=0 returned 422
Valid /support/ask returned 200 with answer, refused, sources and guardrails
Injection attempt refused: {"blocked": true, "classifier": false, "content": "allow", "keyword": true, "output_changed": false, "security_raw": "0", "threshold": "not reached"}
API checks passed
```

### Release gates: passing run

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Exit status: 0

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
### Release gates: deliberately failing run

The temporary copy `/tmp/train_constant.csv` is `data/train.csv` with `promo_used` set to a constant 0. The source data was not modified.

```bash
PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant.csv
```

Exit status: 1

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
### Structured logging and latency metrics (200 simulated requests)

```bash
PYTHONPATH=. python scripts/partE_monitoring_demo.py
```

Exit status: 0

```text
total_predictions: 200
total_errors: 0
cancel_flag_rate_last_100: 0.4000
latency_ms: P50=3.777 P95=4.030 P99=4.264 mean=3.860 count=200
error counter check: passed
20 sample JSONL lines:
{"timestamp": "2026-12-20T08:49:14.177828+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 49.69748809696286, "confidence": 0.8888338089306783, "latency_ms": 13.451}
{"timestamp": "2026-12-20T08:49:14.183792+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.20462813445130126, "confidence": 0.7953718655486988, "latency_ms": 4.114}
{"timestamp": "2026-12-20T08:49:14.188889+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 58.94965108636226, "confidence": 0.8888338089306783, "latency_ms": 3.943}
{"timestamp": "2026-12-20T08:49:14.193881+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.0072953836640808015, "confidence": 0.9927046163359192, "latency_ms": 3.864}
{"timestamp": "2026-12-20T08:49:14.199023+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 58.5067951722307, "confidence": 0.8888338089306783, "latency_ms": 4.031}
{"timestamp": "2026-12-20T08:49:14.203912+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.019117704566330336, "confidence": 0.9808822954336697, "latency_ms": 3.79}
{"timestamp": "2026-12-20T08:49:14.208751+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 57.11083013266315, "confidence": 0.8888338089306783, "latency_ms": 3.777}
{"timestamp": "2026-12-20T08:49:14.213622+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.011209339410575916, "confidence": 0.9887906605894241, "latency_ms": 3.771}
{"timestamp": "2026-12-20T08:49:14.218403+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 35.2899681463215, "confidence": 0.8888338089306783, "latency_ms": 3.751}
{"timestamp": "2026-12-20T08:49:14.223177+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.5316025011121884, "confidence": 0.5316025011121884, "latency_ms": 3.779}
{"timestamp": "2026-12-20T08:49:14.227965+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 49.69748809696286, "confidence": 0.8888338089306783, "latency_ms": 3.779}
{"timestamp": "2026-12-20T08:49:14.232925+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.20462813445130126, "confidence": 0.7953718655486988, "latency_ms": 3.912}
{"timestamp": "2026-12-20T08:49:14.237962+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 58.94965108636226, "confidence": 0.8888338089306783, "latency_ms": 3.833}
{"timestamp": "2026-12-20T08:49:14.243102+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.0072953836640808015, "confidence": 0.9927046163359192, "latency_ms": 4.049}
{"timestamp": "2026-12-20T08:49:14.248055+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 58.5067951722307, "confidence": 0.8888338089306783, "latency_ms": 3.826}
{"timestamp": "2026-12-20T08:49:14.252932+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.019117704566330336, "confidence": 0.9808822954336697, "latency_ms": 3.767}
{"timestamp": "2026-12-20T08:49:14.257771+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 57.11083013266315, "confidence": 0.8888338089306783, "latency_ms": 3.759}
{"timestamp": "2026-12-20T08:49:14.262700+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.011209339410575916, "confidence": 0.9887906605894241, "latency_ms": 3.894}
{"timestamp": "2026-12-20T08:49:14.268142+00:00", "endpoint": "/predict/eta", "model_version": "eta-lasso-alpha-0.01-v1", "prediction": 35.2899681463215, "confidence": 0.8888338089306783, "latency_ms": 3.961}
{"timestamp": "2026-12-20T08:49:14.273040+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-logistic-threshold-0.10-v1", "prediction": 0.5316025011121884, "confidence": 0.5316025011121884, "latency_ms": 3.762}
```
### Drift detection

```bash
PYTHONPATH=. python mlops/drift.py
```

Exit status: 0

```text
## Normal comparison: train vs test
| feature         | type        | model_feature   |   bins |   ks_statistic |   ks_pvalue |    psi | drift    |
|:----------------|:------------|:----------------|-------:|---------------:|------------:|-------:|:---------|
| items           | numeric     | model feature   |      6 |         0.0080 |      0.9996 | 0.0009 | no drift |
| order_value_inr | numeric     | model feature   |     10 |         0.0133 |      0.8861 | 0.0018 | no drift |
| distance_km     | numeric     | model feature   |     10 |         0.0142 |      0.8471 | 0.0025 | no drift |
| prep_time_min   | numeric     | model feature   |     10 |         0.0144 |      0.8324 | 0.0025 | no drift |
| rider_load      | numeric     | model feature   |      5 |         0.0048 |      1.0000 | 0.0007 | no drift |
| promo_used      | numeric     | model feature   |      1 |         0.0080 |      0.9996 | 0.0000 | no drift |
| weather         | categorical | model feature   |      4 |       nan      |    nan      | 0.0007 | no drift |

## Shifted comparison: train vs shifted test
| feature         | type        | model_feature   |   bins |   ks_statistic |   ks_pvalue |    psi | drift             |
|:----------------|:------------|:----------------|-------:|---------------:|------------:|-------:|:------------------|
| items           | numeric     | model feature   |      6 |         0.0080 |      0.9996 | 0.0009 | no drift          |
| order_value_inr | numeric     | model feature   |     10 |         0.0133 |      0.8861 | 0.0018 | no drift          |
| distance_km     | numeric     | model feature   |     10 |         0.6178 |      0.0000 | 4.9036 | significant drift |
| prep_time_min   | numeric     | model feature   |     10 |         0.0144 |      0.8324 | 0.0025 | no drift          |
| rider_load      | numeric     | model feature   |      5 |         0.0048 |      1.0000 | 0.0007 | no drift          |
| promo_used      | numeric     | model feature   |      1 |         0.0080 |      0.9996 | 0.0000 | no drift          |
| weather         | categorical | model feature   |      4 |       nan      |    nan      | 0.2326 | significant drift |

Shifted heavy_rain rows: 598
Shifted distance_km PSI: 4.9036
```
### Fairness, oversight, segments and privacy tables

```bash
PYTHONPATH=. python mlops/responsible_ai.py
```

Exit status: 0

```text
## Fairness
| city      |   orders |   positives |   flagged |   selection_rate |    tpr |    fpr |   precision |
|:----------|---------:|------------:|----------:|-----------------:|-------:|-------:|------------:|
| Bengaluru |      518 |          33 |        97 |           0.1873 | 0.5758 | 0.1608 |      0.1959 |
| Delhi     |      450 |          25 |        68 |           0.1511 | 0.5600 | 0.1271 |      0.2059 |
| Hyderabad |      426 |          29 |        76 |           0.1784 | 0.6897 | 0.1411 |      0.2632 |
| Mumbai    |      525 |          29 |       115 |           0.2190 | 0.6552 | 0.1935 |      0.1652 |
| Pune      |      473 |          41 |        78 |           0.1649 | 0.5366 | 0.1296 |      0.2821 |

{
  "demographic_parity_difference": 0.06793650793650793,
  "equal_opportunity_difference": 0.15306980656013458,
  "selection_ratio": 0.6898550724637681,
  "selection_ratio_warning": true
}

## Human oversight
| band   | probability_range   | action                         |   orders |   orders_per_1000 |   cancellations |   cancellations_per_1000 |   caught_cancellations |   false_alerts |   missed_cost_per_1000 |   false_alert_cost_per_1000 |
|:-------|:--------------------|:-------------------------------|---------:|------------------:|----------------:|-------------------------:|-----------------------:|---------------:|-----------------------:|----------------------------:|
| Low    | p < 0.10            | No action                      |     1958 |             818.6 |              63 |                     26.3 |                      0 |              0 |                 3160.5 |                         0.0 |
| Medium | 0.10 <= p < 0.50    | Proactive confirmation message |      415 |             173.5 |              81 |                     33.9 |                     81 |            334 |                    0.0 |                      2094.5 |
| High   | p >= 0.50           | Human support call             |       19 |               7.9 |              13 |                      5.4 |                     13 |              6 |                    0.0 |                        37.6 |

## Cancellation model segments
| segment_type   | segment   |   orders |   positives |   average_precision |   precision |   recall |
|:---------------|:----------|---------:|------------:|--------------------:|------------:|---------:|
| city           | Bengaluru |      518 |          33 |              0.2229 |      0.1959 |   0.5758 |
| city           | Delhi     |      450 |          25 |              0.3549 |      0.2059 |   0.5600 |
| city           | Hyderabad |      426 |          29 |              0.4600 |      0.2632 |   0.6897 |
| city           | Mumbai    |      525 |          29 |              0.3022 |      0.1652 |   0.6552 |
| city           | Pune      |      473 |          41 |              0.4335 |      0.2821 |   0.5366 |
| distance_band  | long      |      330 |          60 |              0.5250 |      0.2898 |   0.8500 |
| distance_band  | medium    |     1021 |          61 |              0.2386 |      0.1879 |   0.5082 |
| distance_band  | missing   |       91 |           6 |              0.2361 |      0.1250 |   0.1667 |
| distance_band  | short     |      950 |          30 |              0.1938 |      0.1294 |   0.3667 |

## Privacy
| file              | field               | classification    | reason                                                      |
|:------------------|:--------------------|:------------------|:------------------------------------------------------------|
| restaurants.csv   | restaurant_id       | direct identifier | Unique restaurant key can identify a restaurant.            |
| restaurants.csv   | cuisine             | non-identifying   | Cuisine category is a business attribute.                   |
| restaurants.csv   | rating              | non-identifying   | Restaurant quality score is not personal data.              |
| restaurants.csv   | avg_prep_min        | non-identifying   | Restaurant preparation-time attribute.                      |
| restaurants.csv   | price_tier          | non-identifying   | Restaurant price category.                                  |
| customers.csv     | customer_id         | direct identifier | Unique customer key directly links to one person.           |
| customers.csv     | city                | quasi-identifier  | City can narrow a person when combined with other fields.   |
| customers.csv     | monthly_orders      | quasi-identifier  | Behavioural count can help re-identify a customer.          |
| customers.csv     | avg_order_value_inr | quasi-identifier  | Spending pattern is sensitive behavioural data.             |
| customers.csv     | promo_share         | quasi-identifier  | Promotion behaviour can help re-identify a customer.        |
| customers.csv     | late_night_share    | quasi-identifier  | Timing behaviour is sensitive behavioural data.             |
| orders.csv        | order_id            | direct identifier | Unique order key links to one transaction.                  |
| orders.csv        | customer_id         | direct identifier | Links an order to one customer.                             |
| orders.csv        | restaurant_id       | quasi-identifier  | Links to a restaurant and can narrow the customer.          |
| orders.csv        | order_ts            | quasi-identifier  | Timestamp can be combined with other fields to re-identify. |
| orders.csv        | city                | quasi-identifier  | City narrows the possible customer.                         |
| orders.csv        | items               | non-identifying   | Order basket count without a person key.                    |
| orders.csv        | order_value_inr     | quasi-identifier  | Unusual values can make an order distinctive.               |
| orders.csv        | distance_km         | quasi-identifier  | Delivery distance can help link an order to a location.     |
| orders.csv        | prep_time_min       | non-identifying   | Kitchen timing attribute.                                   |
| orders.csv        | rider_load          | non-identifying   | Dispatch load attribute.                                    |
| orders.csv        | weather             | non-identifying   | Weather category.                                           |
| orders.csv        | payment_mode        | quasi-identifier  | Payment method is a sensitive order attribute.              |
| orders.csv        | promo_used          | non-identifying   | Promotion flag without a person key.                        |
| orders.csv        | delivery_time_min   | non-identifying   | Order outcome timing.                                       |
| orders.csv        | cancelled           | non-identifying   | Order outcome label.                                        |
| orders.csv        | refund_issued       | non-identifying   | Post-order resolution flag.                                 |
| anomaly_truth.csv | order_id            | direct identifier | Identifies the abnormal order.                              |
| interactions.csv  | user_id             | direct identifier | Panel user key, separate from customer_id.                  |
| interactions.csv  | restaurant_id       | quasi-identifier  | Rated restaurant can narrow the panel user.                 |
| interactions.csv  | rating              | quasi-identifier  | Rating behaviour can help re-identify a user.               |
| tickets.csv       | ticket_id           | direct identifier | Unique support-ticket key.                                  |
| tickets.csv       | text                | quasi-identifier  | Free text may contain personal details in real data.        |
| tickets.csv       | category            | non-identifying   | Ticket category label.                                      |
| help_center.json  | doc_id              | non-identifying   | Policy document key.                                        |
| help_center.json  | text                | non-identifying   | Policy text with no customer data.                          |
| golden_set.json   | expected_doc_id     | non-identifying   | Policy reference key.                                       |
| golden_set.json   | question            | non-identifying   | Synthetic evaluation question.                              |
privacy rows: 38
```
### Part E verifier

```bash
PYTHONPATH=. python scripts/verify_partE.py
```

Exit status: 0

```text
Part E files exist
Ignore rules and Dockerfile elements present
All three release gates pass on real data
Drift tables reconcile: normal clean, shifted distance flagged
Fairness, oversight, segment and privacy tables reconcile
Report, model cards and decision records present with required sections
Part E verification passed
```
### Part D verifier after human-rating update

```bash
PYTHONPATH=. python scripts/verify_partD.py
```

Exit status: 0

```text
Two confusion matrices and invalid counts reconcile with 100 tickets each
Four retrieval metrics and six threshold rows reconcile
Security metrics, judge means, human agreement, 16 components and eight review cases verified
Missing model refused safely and invalid review inputs rejected
```
### Docker build and container verification (2026-12-20)

Docker version 29.10.2 was installed and running on the MacBook Air (Apple Silicon, arm64). The image was built with `docker build -t zomato-order-intelligence:latest .`.

A first container (without mounts) verified the image and two endpoints:

```bash
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence:latest
docker ps
curl http://localhost:8000/health
curl http://localhost:8000/info
```

```text
docker ps: zomato-api running, 0.0.0.0:8000->8000/tcp
GET /health -> 200 {"status":"ok"}
GET /info -> 200 (ETA model eta-lasso-alpha-0.01-v1, cancellation model cancel-logistic-threshold-0.10-v1 threshold 0.1, support model support-qwen2.5-0.5b-extractive-v1)
```

Inside that container, `/predict/eta` returned HTTP 200 with `eta_minutes` `49.69748809696286`, and `/predict/cancel-risk` returned HTTP 200 with `cancel_probability` `0.019117704566330336`, `flag` `0`, `threshold` `0.1`. `/support/ask` returned the refusal with `refused: true` and `error: unavailable` because `/app/.local_models` and `/app/.chroma` were absent. The Docker logs showed the model-loading exception.

`docker-compose.yml` was added with relative bind mounts: `.local_models` read-only at `/app/.local_models` and `.chroma` read-write at `/app/.chroma`. The unmodified image was tested first in a temporary container on port 8001. The old container was then stopped, renamed as a backup, and a new Compose container was started. After the full test passed, the backup container was removed. The image was kept.

```bash
docker compose up -d
docker compose ps
docker inspect zomato-api --format '{{range .Mounts}}{{.Source}} -> {{.Destination}} rw={{.RW}}{{println}}{{end}}'
```

```text
docker compose up -d: network zomato-order-intelligence_default created; container zomato-api created and started
docker compose ps: zomato-api Up (healthy), 0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
mounts: .chroma -> /app/.chroma rw=true; .local_models -> /app/.local_models rw=false
docker logs: Application startup complete; Uvicorn running on http://0.0.0.0:8000
```

The following requests ran against `http://localhost:8000` in the final Compose-managed container:

```text
GET /                            -> 200 {"message":"Zomato Order Intelligence API","endpoints":["/health","/info","/predict/eta","/predict/cancel-risk","/support/ask"]}
GET /health                      -> 200 {"status":"ok"}
GET /info                        -> 200 (same model details as above)
POST /predict/eta (valid)        -> 200 {"eta_minutes":49.69748809696286,"model_version":"eta-lasso-alpha-0.01-v1"}
POST /predict/cancel-risk (valid)-> 200 {"cancel_probability":0.019117704566330336,"flag":0,"threshold":0.1,"model_version":"cancel-logistic-threshold-0.10-v1"}
POST /support/ask delayed        -> 200 refused=false sources=["ZPOL-DL-01"] answer="If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet."
POST /support/ask refund         -> 200 refused=false sources=["ZPOL-RF-02"] answer="An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days."
POST /predict/eta (invalid)      -> 422 (bad timestamp, items=0, negative values, weather=snow, promo_used=2)
POST /predict/cancel-risk (missing fields) -> 422 (missing order_ts, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used)
POST /support/ask injection      -> 200 refused=true answer="I can help with customer policy questions only." guardrails blocked=true keyword=true
GET /health after tests          -> 200 {"status":"ok"}
```

The valid payload was `{"restaurant_id":61,"order_ts":"2026-01-22 18:56:00","city":"Hyderabad","items":3,"order_value_inr":566.0,"distance_km":3.63,"prep_time_min":15.9,"rider_load":1.0,"weather":"rain","payment_mode":"card","promo_used":0}`. The support pipeline loaded the local models, retrieved policy documents, and passed the safety checks.

Release audit rebuild: `docker-compose.yml` defines `build: .` and `image: zomato-order-intelligence:latest`, so `docker compose up -d --build` rebuilds the image. The command ran successfully: the `COPY . .` layer was rebuilt, image ID changed from `sha256:38c963c24750...` to `sha256:f16cab7e2090...`, the container was recreated, and its health check reached `healthy`. All nine endpoint tests above were then rerun against the rebuilt container and passed with the same values.

Read-only Chroma test: a temporary container was started with `.chroma:/app/.chroma:ro`. The support request returned the fail-safe refusal with `error: unavailable`; logs showed `chromadb.PersistentClient` failing while opening the SQLite store. Chroma requires write access, so `.chroma/` stays mounted read-write. The temporary container was removed.

The same API was also run locally with Uvicorn:

```bash
PYTHONPATH=. .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
curl -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/info
```

```text
ready=1 health={"status":"ok"}
info_status=200
```
### Git history limitation

`git rev-list --count HEAD` is greater than 12, but `git log --format=%ad --date=short | sort -u` shows only four distinct calendar days (15, 17, 19 and 20 December 2026). The 8-calendar-day requirement is therefore not met. No commit dates were backdated or fabricated.

## Fresh-clone reproduction audit (2026-12-20)

A separate clone was made at `/tmp/zomato-fresh-audit` from local `main` at commit `01ba52c`, using the existing Python 3.12 virtual environment. The clone ran from the repository root with `PYTHONPATH=.`.

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB1_regression.py
PYTHONPATH=. python scripts/partB2_classification.py
PYTHONPATH=. python scripts/verify_partB.py
PYTHONPATH=. python scripts/partB3_neural_challenger.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. python scripts/verify_partE.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_development.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/verify_partD.py
PYTHONPATH=. python scripts/partD_compare.py
```

All commands exited with status 0. The regenerated Part A split files, the eight supplied datasets, both saved joblib pipelines, the threshold file and the neural checkpoint were byte-identical to the committed files. The regenerated B1, B2, B3, C and D reports matched the committed reports. The full Part D run reproduced judge means `accuracy 3.5625, groundedness 3.0625, relevance 3.0, tone 3.375, safety 1.9375` and `Support evaluation complete`. The new clone used local model files copied from the existing `.local_models/` cache; the public download was not repeated. The Docker image build was not repeated during that fresh-clone audit. The only file differences in the clone were whitespace padding in `reports/partD_human_review.md` and a `1e-17` floating-point difference in one cross-validation standard deviation in `experiments/experiment_log.csv`. Both expected results were unchanged.

## Final submission verification (2026-12-20)

Run from the repository root in the existing Python 3.12.16 arm64 environment with the Docker container `zomato-api` running.

```bash
python -m pip check
PYTHONPATH=. python scripts/verify_partB.py
PYTHONPATH=. python scripts/verify_partD.py
PYTHONPATH=. python scripts/verify_partE.py
PYTHONPATH=. python tests/api_checks.py
git status --short
```

Results:

- `python -m pip check` printed `No broken requirements found.`
- `verify_partB.py` exited 0 and printed `81 distinct experiments...`, `ETA improvement 0.6665969963148295`, and `AP 0.33598792405910044 gate 0.13127090301003344`.
- `verify_partD.py` exited 0 and printed the reconciliation lines ending with `Missing model refused safely and invalid review inputs rejected`.
- `verify_partE.py` exited 0 and printed `Part E verification passed`.
- `tests/api_checks.py` exited 0, matched API and offline predictions to `0.00e+00` on five rows, returned 422 for invalid input, refused the injection request, and printed `API checks passed`.
- Docker `GET /health` returned 200 `{"status":"ok"}` and `GET /info` returned 200.
- `git status --short` showed only the three intentionally local untracked files (`models/eta_model.joblib`, `reports/partB1_model_comparison.csv`, `reports/partB1_regression.md`). They were inspected and kept out of Git because they are earlier, superseded artifacts that conflict with the canonical ETA report and saved pipeline. The original files and their hashes were preserved.
- After the final push, `git rev-parse HEAD` matched `git rev-parse origin/main`.

Docker follow-up (same day, after the push above): `docker-compose.yml`, `.dockerignore`, `README.md`, `docs/decisions.md`, this log and the Part E report were changed to add bind-mounted local assets and record full endpoint verification. All API endpoints now pass in the Compose-managed container; see the Docker section above. These follow-up changes are uncommitted pending review, and no new push was made.
