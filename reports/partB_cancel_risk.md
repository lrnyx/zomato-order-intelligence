# B2 · Cancellation risk | Laranya Kandula · IITP-AIML-2601

Draft for review. Check the business assumptions and express interpretations in your own words.

## Rare events

Positive means cancelled = 1. A constant negative decision gets credit for every completed order.

| split   |   negatives |   positives |     rate |   dummy_accuracy |   no_skill_AP |
|:--------|------------:|------------:|---------:|-----------------:|--------------:|
| Train   |        8942 |         626 | 0.065426 |         0.934574 |      0.065426 |
| Test    |        2235 |         157 | 0.065635 |         0.934365 |      0.065635 |

Accuracy can look high while missing every cancellation. ROC-AUC evaluates ranking
against all negatives, so a modest false-positive rate can still overwhelm operations.
PR-AUC here means average precision (AP), summing precision weighted by increments
in recall. It shows how many flagged orders are relevant as coverage grows.
The no-skill reference is prevalence.

## Order-time leakage register

| Excluded raw field | Reason |
|---|---|
| order_id | Unique key with no reusable signal |
| customer_id | Avoid memorizing individual customers |
| restaurant_id | Used only for metadata and training order counts |
| order_ts | Replaced by hour, evening peak (19–21 inclusive) and cyclic terms |
| is_value_outlier | Avoid dependence on prior dataset-level flagging |
| delivery_time_min | ETA target observed after fulfilment |
| cancelled | Classification target known after ordering |
| refund_issued | Downstream resolution |

We assume prep_time_min is a kitchen estimate and rider_load is a live dispatch snapshot.
Actual preparation duration or subsequent workload would leak future information.
Restaurant attributes must also be available at checkout. Counts are frozen once from
all training orders (unknown IDs get zero). They use no labels, but include validation
order volumes by design. Median and mode imputation, scaling and encoding are fitted
within training folds. Unknown categories encode as zeros.

For the leakage demonstration alone, adding the later refund decision and realized
delivery minutes to default logistic inputs gave test ROC-AUC 0.998065.
Neither outcome exists at checkout. This score is ineligible for model selection.

## Five training comparisons

Same shuffled stratified five folds (seed 42). Means use default decisions for
precision, recall and F1 and continuous scores for ranking. SD is across folds.
SMOTE interpolates only transformed training rows inside the pipeline. Synthetic
dummy combinations may be fractional. XGB positive weight was 14.28435.

| Model    |   Precision |   Recall |       F1 |       AP |      ROC |    AP SD |
|:---------|------------:|---------:|---------:|---------:|---------:|---------:|
| Default  |    0.505207 | 0.049486 | 0.089602 | 0.262533 | 0.779721 | 0.034397 |
| XGB      |    0.163379 | 0.658133 | 0.261501 | 0.261946 | 0.779620 | 0.027215 |
| SMOTE    |    0.155631 | 0.691810 | 0.254030 | 0.250323 | 0.775377 | 0.029106 |
| Balanced |    0.152526 | 0.682159 | 0.249220 | 0.249559 | 0.777249 | 0.029324 |
| Forest   |    0.196628 | 0.541486 | 0.288234 | 0.246496 | 0.773365 | 0.034525 |

Default won by mean AP. Gap 0.000588 versus runner-up is
a near-tie within one fold SD of at least one contender.
Fold variation is descriptive and cannot prove superiority.

## Logistic test diagnostics at 0.5

Matrices list [[TN, FP], [FN, TP]]. Cell-based precision, recall and F1 matched sklearn.
Cost uses INR per 1,000 orders.

|          |   threshold | matrix                   |   precision |   recall |      F1 |       cost |
|:---------|------------:|:-------------------------|------------:|---------:|--------:|-----------:|
| Default  |     0.50000 | [[2229, 6], [144, 13]]   |     0.68421 |  0.08280 | 0.14773 | 7261.70569 |
| Balanced |     0.50000 | [[1654, 581], [41, 116]] |     0.16643 |  0.73885 | 0.27166 | 5700.25084 |

|      order_id |   Default probability |   Default class |   Balanced probability |   Balanced class |
|--------------:|----------------------:|----------------:|-----------------------:|-----------------:|
| 100376.000000 |              0.019118 |        0.000000 |               0.188557 |         0.000000 |
| 105045.000000 |              0.204628 |        0.000000 |               0.783899 |         1.000000 |
| 105272.000000 |              0.011209 |        0.000000 |               0.131911 |         0.000000 |
| 104708.000000 |              0.007295 |        0.000000 |               0.093748 |         0.000000 |
| 101619.000000 |              0.531603 |        1.000000 |               0.939055 |         1.000000 |

## Operating point

For each threshold from 0.05 through 0.95 by 0.01, flag scores at or above the cutoff.
Minimize (120 × FN + 15 × FP) × 1000 / orders on out-of-fold training predictions,
breaking ties toward the lower threshold. Minimum INR 5667.33 at 0.10.
The same folds informed model selection, so this estimate may be optimistic.

|   threshold | matrix                  |   precision |   recall |      F1 |       cost |
|------------:|:------------------------|------------:|---------:|--------:|-----------:|
|     0.50000 | [[2229, 6], [144, 13]]  |     0.68421 |  0.08280 | 0.14773 | 7261.70569 |
|     0.10000 | [[1895, 340], [63, 94]] |     0.21659 |  0.59873 | 0.31810 | 5292.64214 |

On test data the selected cutoff catches 94
cancellations. Review the false-alert workload before deployment. Test AP 0.335988
versus twice prevalence 0.131271 (pass),
ROC-AUC 0.806116. Cost assumes fixed error prices and ignores intervention effectiveness.

## Gini tree diagnostic

Root impurity 1 − sum of squared class proportions = 0.122291609574, verified within 1e-9.
Depth 4 and minimum 60 orders per leaf changed the train minus test gap
by -0.92556. A smaller gap suggests less memorization.

| Tree   |   Train AP |   Test AP |       Gap |
|:-------|-----------:|----------:|----------:|
| Full   |   1.000000 |  0.078658 |  0.921342 |
| Pruned |   0.203167 |  0.207385 | -0.004218 |

Rules use standardized numeric values and encoded indicators. Weights count negatives then positives.

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- weights: [55.00, 37.00] class: 0
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- weights: [75.00, 24.00] class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- weights: [83.00, 17.00] class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour_sin <= -0.04
|   |   |   |   |--- weights: [52.00, 39.00] class: 0
|   |   |   |--- hour_sin >  -0.04
|   |   |   |   |--- weights: [51.00, 19.00] class: 0

```

## XGBoost explanations

These explain the weighted XGB candidate only. Treat its scores as relative risk,
since class weighting can distort probabilities. Effects describe model associations,
without establishing causes. Mean absolute SHAP over test orders in log-odds

|                  |   Mean absolute SHAP |
|:-----------------|---------------------:|
| rider_load       |             0.410856 |
| distance_km      |             0.401086 |
| payment_mode_cod |             0.379928 |
| order_value_inr  |             0.372654 |
| promo_used       |             0.200013 |

### Highest · order 107570

XGB risk score 93.23792%. Base 0.0003951 plus all contributions +2.6234283 gives 2.6238234 versus raw log-odds 2.6238232 (absolute difference 1.96e-07).

- distance km of 10.66 raised the cancellation score (distance_km +0.72528 log-odds).
- weather of heavy_rain raised the cancellation score (weather_heavy_rain +0.64555 log-odds).
- payment mode of cod raised the cancellation score (payment_mode_cod +0.48064 log-odds).

### Near median · order 102353

XGB risk score 32.10593%. Base 0.0003951 plus all contributions -0.7493029 gives -0.7489078 versus raw log-odds -0.7489078 (absolute difference 1.14e-08).

- order value inr of 198.0 lowered the cancellation score (order_value_inr -0.99717 log-odds).
- distance km of 13.06 raised the cancellation score (distance_km +0.93173 log-odds).
- avg prep min of 28.1 lowered the cancellation score (avg_prep_min -0.36962 log-odds).

### Lowest · order 104266

XGB risk score 3.02992%. Base 0.0003951 plus all contributions -3.4662605 gives -3.4658654 versus raw log-odds -3.4658649 (absolute difference 5.11e-07).

- rider load of 0.0 lowered the cancellation score (rider_load -1.02048 log-odds).
- promo used of 1 lowered the cancellation score (promo_used -0.69637 log-odds).
- distance km of unknown (imputed) lowered the cancellation score (distance_km -0.41289 log-odds).


The full training fit is in models/cancel_pipeline.joblib (3578 bytes). Apply models/cancel_threshold.json
to predict_proba column 1. Never load untrusted joblib files.
