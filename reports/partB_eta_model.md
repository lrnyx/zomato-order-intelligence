# B1 · Delivery time | Laranya Kandula · IITP-AIML-2601

Draft. Review interpretations and rewrite in your own words before submitting.

Supervised regression predicts delivery_time_min. RMSE penalizes large misses more heavily.
The constant training mean of 53.917 minutes gives test RMSE 14.7496.
The lowest five-fold mean RMSE selected Lasso before test access.
After full refitting its test RMSE was 4.9176 minutes, a 66.66% reduction
against a 30% target (pass). MAE 3.5317 minutes is the
average absolute miss. R² 0.8888 measures variance explained relative to the test mean.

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

## Training comparison

Shuffled KFold (seed 42), exhaustive grids except 20 random XGB configurations.
The shared 20% holdout overlaps CV and serves only as a diagnostic.
Best per family in minutes (fold population SD included)

| model      | params_json                                                                    |   cv_rmse_mean |   cv_rmse_std |
|:-----------|:-------------------------------------------------------------------------------|---------------:|--------------:|
| Lasso      | {"alpha": 0.01}                                                                |       4.791736 |      0.148107 |
| ElasticNet | {"alpha": 0.001, "l1_ratio": 0.7}                                              |       4.793058 |      0.147327 |
| Ridge      | {"alpha": 1.0}                                                                 |       4.793362 |      0.146967 |
| OLS        | {}                                                                             |       4.793385 |      0.146822 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 2, "learning_rate": 0.08} |       4.883399 |      0.141723 |
| RF         | {}                                                                             |       5.316138 |      0.130854 |
| KNN        | {"n_neighbors": 15}                                                            |       6.926666 |      0.217299 |

## Linear effects

Rank with intercept 32/32. Largest absolute OLS coefficients

|                    |   Minutes |
|:-------------------|----------:|
| weather_heavy_rain |   14.0817 |
| distance_km        |   10.9922 |
| weather_rain       |    6.0134 |

Holding other encoded inputs fixed, add the signed minutes per training standard
deviation for numeric inputs, or for switching a dummy on from its reference.
Related terms such as rain distance can move together in real orders.
Dropped references are {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'band': 'long'}.
Lasso set 8 coefficients exactly to zero (items, price_tier, hour_sin, hour_cos, city_Mumbai, payment_mode_cod, payment_mode_wallet, cuisine_Pizza).
A zero dummy adds no separate shift versus its reference. The L1 penalty has a
corner at zero that allows exact removal. Smooth squared L2 usually shrinks effects continuously.

## Ensemble checks

Forest OOB R² 0.8668, validation R² 0.8648.
Training impurity reduction can favor inputs with many possible splits.
Permutation measures validation RMSE increase in minutes after shuffling an encoded
column. Correlated substitutes can mask importance and shuffled dummies can be unrealistic.

|               |   Impurity share |
|:--------------|-----------------:|
| distance_km   |        0.664648  |
| prep_time_min |        0.149904  |
| rain_distance |        0.0581579 |
| rider_load    |        0.0262298 |
| peak          |        0.0230921 |

|               |   Permutation |
|:--------------|--------------:|
| distance_km   |     10.1992   |
| prep_time_min |      3.36033  |
| rain_distance |      1.5208   |
| rider_load    |      0.726844 |
| peak          |      0.721749 |

Separate XGB diagnostic using the CV-best XGB settings with a 1000-round cap and
20-round patience reached zero-based best iteration 235
(validation RMSE 4.8937). Only the 80% subset fitted its transformers.

## Test residuals

Actual minus forecast, mean -0.0450 and sample SD 4.9184 minutes.
Positive errors mean the order took longer than promised.

| Group     |   Orders |   RMSE |   Residual SD |
|:----------|---------:|-------:|--------------:|
| Bengaluru | 518.0000 | 4.6188 |        4.6231 |
| Delhi     | 450.0000 | 4.7394 |        4.7435 |
| Hyderabad | 426.0000 | 4.9281 |        4.9337 |
| Mumbai    | 525.0000 | 4.8216 |        4.8261 |
| Pune      | 473.0000 | 5.4666 |        5.4598 |

Short ≤3 km, medium (3,7] km, long >7 km. Missing original distances are separate.

| Group   |    Orders |    RMSE |   Residual SD |
|:--------|----------:|--------:|--------------:|
| short   |  950.0000 |  3.5893 |        3.5912 |
| medium  | 1021.0000 |  4.1990 |        4.1931 |
| long    |  330.0000 |  5.5860 |        5.5879 |
| missing |   91.0000 | 13.7905 |       13.8380 |

Spread increases monotonically
across observed bands (3.59 → 4.19 → 5.59 minutes).
Highest segment RMSE occurs in **missing**. Treat these promises with extra caution.
Imputation loses order-specific information. Small groups have uncertain estimates
and random splits on synthetic data cannot establish future performance.

## Saved pipeline

models/eta_pipeline.joblib · 3444 bytes · SHA-256 161a14deee5aa86a2350dd09a9a287566ad6fa6132c37bcee59e9b5eced4cc3c

Keep the restaurant lookup available. Never load untrusted joblib files.

## All CV configurations

| model      | params_json                                                                    |   cv_rmse_mean |   cv_rmse_std |
|:-----------|:-------------------------------------------------------------------------------|---------------:|--------------:|
| OLS        | {}                                                                             |       4.793385 |      0.146822 |
| KNN        | {"n_neighbors": 3}                                                             |       7.700315 |      0.143519 |
| KNN        | {"n_neighbors": 5}                                                             |       7.250825 |      0.204632 |
| KNN        | {"n_neighbors": 7}                                                             |       7.075793 |      0.226192 |
| KNN        | {"n_neighbors": 9}                                                             |       6.974496 |      0.212758 |
| KNN        | {"n_neighbors": 11}                                                            |       6.956580 |      0.230165 |
| KNN        | {"n_neighbors": 13}                                                            |       6.938275 |      0.217758 |
| KNN        | {"n_neighbors": 15}                                                            |       6.926666 |      0.217299 |
| KNN        | {"n_neighbors": 17}                                                            |       6.934980 |      0.220142 |
| KNN        | {"n_neighbors": 19}                                                            |       6.944258 |      0.223235 |
| KNN        | {"n_neighbors": 21}                                                            |       6.956856 |      0.235368 |
| KNN        | {"n_neighbors": 23}                                                            |       6.965964 |      0.231719 |
| KNN        | {"n_neighbors": 25}                                                            |       6.984615 |      0.234541 |
| KNN        | {"n_neighbors": 27}                                                            |       7.008915 |      0.230304 |
| KNN        | {"n_neighbors": 29}                                                            |       7.023018 |      0.222223 |
| KNN        | {"n_neighbors": 31}                                                            |       7.046477 |      0.220676 |
| Ridge      | {"alpha": 0.0001}                                                              |       4.793385 |      0.146822 |
| Ridge      | {"alpha": 0.00031622776601683794}                                              |       4.793385 |      0.146822 |
| Ridge      | {"alpha": 0.001}                                                               |       4.793385 |      0.146823 |
| Ridge      | {"alpha": 0.0031622776601683794}                                               |       4.793385 |      0.146823 |
| Ridge      | {"alpha": 0.01}                                                                |       4.793385 |      0.146824 |
| Ridge      | {"alpha": 0.03162277660168379}                                                 |       4.793384 |      0.146827 |
| Ridge      | {"alpha": 0.1}                                                                 |       4.793382 |      0.146837 |
| Ridge      | {"alpha": 0.31622776601683794}                                                 |       4.793375 |      0.146868 |
| Ridge      | {"alpha": 1.0}                                                                 |       4.793362 |      0.146967 |
| Ridge      | {"alpha": 3.1622776601683795}                                                  |       4.793414 |      0.147279 |
| Ridge      | {"alpha": 10.0}                                                                |       4.794416 |      0.148259 |
| Lasso      | {"alpha": 0.0001}                                                              |       4.793327 |      0.146842 |
| Lasso      | {"alpha": 0.00031622776601683794}                                              |       4.793215 |      0.146899 |
| Lasso      | {"alpha": 0.001}                                                               |       4.792868 |      0.147042 |
| Lasso      | {"alpha": 0.0031622776601683794}                                               |       4.792053 |      0.147520 |
| Lasso      | {"alpha": 0.01}                                                                |       4.791736 |      0.148107 |
| Lasso      | {"alpha": 0.03162277660168379}                                                 |       4.794717 |      0.150563 |
| Lasso      | {"alpha": 0.1}                                                                 |       4.844361 |      0.159088 |
| Lasso      | {"alpha": 0.31622776601683794}                                                 |       5.204196 |      0.172176 |
| Lasso      | {"alpha": 1.0}                                                                 |       5.989950 |      0.165083 |
| Lasso      | {"alpha": 3.1622776601683795}                                                  |       8.321976 |      0.178442 |
| Lasso      | {"alpha": 10.0}                                                                |      13.503126 |      0.313048 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.3}                                             |       4.793352 |      0.146906 |
| ElasticNet | {"alpha": 0.0001, "l1_ratio": 0.7}                                             |       4.793337 |      0.146869 |
| ElasticNet | {"alpha": 0.00031622776601683794, "l1_ratio": 0.3}                             |       4.793313 |      0.147085 |
| ElasticNet | {"alpha": 0.00031622776601683794, "l1_ratio": 0.7}                             |       4.793247 |      0.146978 |
| ElasticNet | {"alpha": 0.001, "l1_ratio": 0.3}                                              |       4.793480 |      0.147668 |
| ElasticNet | {"alpha": 0.001, "l1_ratio": 0.7}                                              |       4.793058 |      0.147327 |
| ElasticNet | {"alpha": 0.0031622776601683794, "l1_ratio": 0.3}                              |       4.796400 |      0.149416 |
| ElasticNet | {"alpha": 0.0031622776601683794, "l1_ratio": 0.7}                              |       4.793250 |      0.148287 |
| ElasticNet | {"alpha": 0.01, "l1_ratio": 0.3}                                               |       4.821144 |      0.154428 |
| ElasticNet | {"alpha": 0.01, "l1_ratio": 0.7}                                               |       4.799847 |      0.151525 |
| ElasticNet | {"alpha": 0.03162277660168379, "l1_ratio": 0.3}                                |       4.942630 |      0.163859 |
| ElasticNet | {"alpha": 0.03162277660168379, "l1_ratio": 0.7}                                |       4.851704 |      0.159728 |
| ElasticNet | {"alpha": 0.1, "l1_ratio": 0.3}                                                |       5.247536 |      0.169823 |
| ElasticNet | {"alpha": 0.1, "l1_ratio": 0.7}                                                |       5.066652 |      0.170312 |
| ElasticNet | {"alpha": 0.31622776601683794, "l1_ratio": 0.3}                                |       5.855513 |      0.171918 |
| ElasticNet | {"alpha": 0.31622776601683794, "l1_ratio": 0.7}                                |       5.520970 |      0.169885 |
| ElasticNet | {"alpha": 1.0, "l1_ratio": 0.3}                                                |       7.492343 |      0.197363 |
| ElasticNet | {"alpha": 1.0, "l1_ratio": 0.7}                                                |       6.694849 |      0.175759 |
| ElasticNet | {"alpha": 3.1622776601683795, "l1_ratio": 0.3}                                 |      10.601441 |      0.240721 |
| ElasticNet | {"alpha": 3.1622776601683795, "l1_ratio": 0.7}                                 |       9.892140 |      0.214956 |
| ElasticNet | {"alpha": 10.0, "l1_ratio": 0.3}                                               |      13.388799 |      0.275733 |
| ElasticNet | {"alpha": 10.0, "l1_ratio": 0.7}                                               |      13.715730 |      0.279601 |
| RF         | {}                                                                             |       5.316138 |      0.130854 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 2, "learning_rate": 0.04} |       4.907589 |      0.154660 |
| XGB        | {"subsample": 0.8, "n_estimators": 200, "max_depth": 4, "learning_rate": 0.12} |       4.987794 |      0.129469 |
| XGB        | {"subsample": 0.8, "n_estimators": 100, "max_depth": 5, "learning_rate": 0.04} |       5.078671 |      0.149253 |
| XGB        | {"subsample": 0.8, "n_estimators": 100, "max_depth": 2, "learning_rate": 0.04} |       6.304016 |      0.212646 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 2, "learning_rate": 0.08} |       4.883399 |      0.141723 |
| XGB        | {"subsample": 0.8, "n_estimators": 200, "max_depth": 2, "learning_rate": 0.12} |       4.895945 |      0.136149 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 3, "learning_rate": 0.04} |       4.899260 |      0.145833 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 3, "learning_rate": 0.08} |       4.925271 |      0.139977 |
| XGB        | {"subsample": 0.8, "n_estimators": 100, "max_depth": 4, "learning_rate": 0.04} |       5.197421 |      0.157386 |
| XGB        | {"subsample": 0.8, "n_estimators": 100, "max_depth": 3, "learning_rate": 0.12} |       4.933964 |      0.126628 |
| XGB        | {"subsample": 1.0, "n_estimators": 350, "max_depth": 5, "learning_rate": 0.08} |       5.062036 |      0.135688 |
| XGB        | {"subsample": 1.0, "n_estimators": 100, "max_depth": 3, "learning_rate": 0.08} |       4.983905 |      0.158623 |
| XGB        | {"subsample": 1.0, "n_estimators": 200, "max_depth": 3, "learning_rate": 0.04} |       4.981454 |      0.143531 |
| XGB        | {"subsample": 1.0, "n_estimators": 200, "max_depth": 5, "learning_rate": 0.08} |       5.008352 |      0.134483 |
| XGB        | {"subsample": 1.0, "n_estimators": 350, "max_depth": 2, "learning_rate": 0.04} |       4.925176 |      0.154351 |
| XGB        | {"subsample": 0.8, "n_estimators": 350, "max_depth": 5, "learning_rate": 0.04} |       4.958503 |      0.139966 |
| XGB        | {"subsample": 0.8, "n_estimators": 200, "max_depth": 3, "learning_rate": 0.12} |       4.932505 |      0.128755 |
| XGB        | {"subsample": 1.0, "n_estimators": 100, "max_depth": 2, "learning_rate": 0.12} |       4.980499 |      0.166488 |
| XGB        | {"subsample": 1.0, "n_estimators": 200, "max_depth": 3, "learning_rate": 0.08} |       4.916377 |      0.134839 |
| XGB        | {"subsample": 1.0, "n_estimators": 200, "max_depth": 4, "learning_rate": 0.08} |       4.951729 |      0.123489 |
