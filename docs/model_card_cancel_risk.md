# Model card · Cancellation-risk classifier

## Overview

| Item | Value |
|---|---|
| Purpose | Estimate cancellation risk at order time and flag orders for support |
| Model | Default logistic regression inside a scikit-learn pipeline |
| Version | `cancel-logistic-threshold-0.10-v1` |
| Artifact | `models/cancel_pipeline.joblib` |
| Threshold | 0.10 from `models/cancel_threshold.json` |
| Target | `cancelled` (0/1) |
| Task | Binary classification with a rare positive class |

## Intended use

The model ranks orders by cancellation risk and produces a flag at the saved
threshold. The flag can trigger the human-oversight actions described in
`reports/partE_serving_and_responsible_ai.md`: no action, a proactive
confirmation message, or a human support call. It is an educational model on
synthetic data. It must not be used to penalise customers, riders or
restaurants automatically.

## Training data

- Training file: `data/train.csv` with 9,568 orders and 626 cancellations
  (6.54%).
- Test file: `data/test.csv` with 2,392 orders and 157 cancellations (6.56%).
- Split: stratified on cancellation, seed 42, created in Part A.
- Features: the same 20 engineered features from `src/features.py` and the
  leakage register used for the ETA model. Outcome fields (`cancelled`,
  `refund_issued`, `delivery_time_min`) and direct identifiers are excluded
  from inputs.
- Preprocessing: median imputation and scaling for numeric features, mode
  imputation and one-hot encoding for categorical features, fitted inside
  training folds.

## Metrics

Overall test results at threshold 0.10:

| Metric | Value |
|---|---:|
| Average precision (PR-AUC) | 0.335988 |
| No-skill AP (positive rate) | 0.065635 |
| Required AP ≥ twice positive rate | 0.131271 |
| ROC-AUC | 0.806116 |
| Precision at 0.10 | 0.2166 |
| Recall at 0.10 | 0.5987 |
| Cost per 1,000 orders at 0.10 | INR 5,292.64 |
| Cost per 1,000 orders at 0.50 | INR 7,261.71 |

The cost uses Part B prices: INR 120 per missed cancellation (false negative)
and INR 15 per false alert (false positive). The Part B Stage 3 MLP challenger
reached test AP 0.284033 at its validation cutoff 0.61 and cost INR 5,499.58
per 1,000, so the logistic model stayed selected.

By city at threshold 0.10:

| City | Orders | Positives | Selection rate | TPR | FPR | Precision | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1873 | 0.5758 | 0.1608 | 0.1959 | 0.2229 |
| Delhi | 450 | 25 | 0.1511 | 0.5600 | 0.1271 | 0.2059 | 0.3549 |
| Hyderabad | 426 | 29 | 0.1784 | 0.6897 | 0.1411 | 0.2632 | 0.4600 |
| Mumbai | 525 | 29 | 0.2190 | 0.6552 | 0.1935 | 0.1652 | 0.3022 |
| Pune | 473 | 41 | 0.1649 | 0.5366 | 0.1296 | 0.2821 | 0.4335 |

By distance band at threshold 0.10:

| Band | Orders | Positives | Precision | Recall | AP |
|---|---:|---:|---:|---:|---:|
| short | 950 | 30 | 0.1294 | 0.3667 | 0.1938 |
| medium | 1,021 | 61 | 0.1879 | 0.5082 | 0.2386 |
| long | 330 | 60 | 0.2898 | 0.8500 | 0.5250 |
| missing | 91 | 6 | 0.1250 | 0.1667 | 0.2361 |

These segment results are produced by `mlops/responsible_ai.py` and match
`reports/partB_cancel_risk.md`.

## Limitations

- Cancellation is rare, so each city has only 25 to 41 positive test cases.
  City-level rates have wide uncertainty.
- The threshold and model were selected on the same out-of-fold predictions,
  so the estimated cost may be optimistic.
- Fixed prices (INR 120 false negative, INR 15 false positive) ignore the real
  cost of contacting a customer and assume interventions work.
- The synthetic random split does not test performance across time, cities or
  new restaurants.
- Linear decision boundaries may miss complex interactions.
- The AP is well above the no-skill baseline but precision is low: many
  flagged orders are false alerts.

## Ethical considerations

- The selection ratio across cities is 0.690, below the 0.80 warning threshold,
  and the equal-opportunity difference is 0.153. Do not use the flag alone for
  punitive action.
- Every flagged order needs an action that helps the customer, not a penalty.
- Keep human oversight bands and review fairness after any retraining.
- Prediction logs store no customer identifiers or request bodies. The model
  must not use refund or delivery outcomes as inputs because they are known
  only after the order fails or completes.
