# Part A - Data Foundation and Statistical Audit

## Cleaning log

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Remove duplicates | 12000 | 1200 |
| Standardise strings | 12000 | 1440 |
| Correct data types | 12000 | 1440 |
| Remove impossible values | 11960 | 1437 |
| Flag outliers - train | 9568 | 1148 |
| Flag outliers - test | 2392 | 289 |
| Imputation - train | 9568 | 0 |
| Imputation - test | 2392 | 0 |

Cleaned row count: 11960.
All cleaning assertions passed.

## Train-test split

| Dataset | Rows | Cancellation rate | Outliers |
|---|---:|---:|---:|
| Train | 9568 | 6.5426% | 124 |
| Test | 2392 | 6.5635% | 30 |

The 80:20 split uses seed 42 and is stratified on cancelled.
IQR fences, medians and weather mode are computed only on training data.
Outliers are retained. The original splits retain missing values for Part B cross-validation.
Both imputed splits contain zero missing values.
