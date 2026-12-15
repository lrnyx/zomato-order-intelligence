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

## Tasks 5 and 6 - Pandas and NumPy analysis

Both left joins passed: 9568 training rows, 0 unmatched restaurants and 0 unmatched customers.

### City and weather summary

| city | weather | mean_eta | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683 | 1332 | 0.0593093 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.164286 |
| Bengaluru | rain | 57.9879 | 420 | 0.052381 |
| Delhi | clear | 51.3877 | 1304 | 0.0521472 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.134228 |
| Delhi | rain | 57.2132 | 409 | 0.0464548 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568455 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.117647 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630137 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732357 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.134409 |
| Mumbai | rain | 58.1499 | 431 | 0.0742459 |
| Pune | clear | 51.6214 | 1372 | 0.0510204 |
| Pune | heavy_rain | 67.6938 | 162 | 0.160494 |
| Pune | rain | 57.2152 | 428 | 0.0560748 |

Cancellation rate is a proportion between 0 and 1.

### Percentage of orders above 60 minutes

| City | Pandas (%) | NumPy (%) |
| --- | --- | --- |
| Bengaluru | 30.2854 | 30.2854 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Mumbai | 30.1085 | 30.1085 |
| Pune | 30.0204 | 30.0204 |

### NumPy mean delivery time matrix (minutes)

| City | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.418 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Maximum absolute difference (late percentage): 0.

Maximum absolute difference (mean ETA): 1.06581410364e-13. Both agree within 1e-6.

## Task 7 - Exploratory analysis

| Variable | Skewness before | Skewness after log1p |
| --- | --- | --- |
| delivery_time_min | 0.71726 | -0.0730065 |
| order_value_inr | 10.5778 | 0.674052 |

log1p is log(1+x); the original data is unchanged.

### Top three correlations with ETA (ranked by absolute Pearson r)

| Feature | Pearson r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.19145 |

Candidate features are numeric order predictors, excluding IDs and post-outcome fields cancelled and refund_issued.

### Data quality

| Dimension | Defect | Affected rows | Cleaning step |
| --- | --- | --- | --- |
| Accuracy | Zero items or negative distance (removed before split) | 40 | 4 |
| Completeness | Missing numeric values or weather NA (training orders) | 1101 | 2 converts NA; task 4 imputes |
| Consistency | Day-first dates, noncanonical cities or INR text (training orders) | 3550 | 2 and 3 |
| Timeliness | Outside allowed dates or future (training orders) | 0 | 3 parses; task 3 validates |

Completeness and consistency count each affected training order once. Accuracy uses the pre-split cleaning log, because discarded rows are not in either split. No test data is used to learn statistics.

## Task 8 - Hypothesis testing

### Test 1 - Weather and delivery time

Shapiro-Wilk uses 500 sampled training orders per weather group (seed 42).

| Test | H0 | H1 | Statistic | p-value | Alpha | Business decision |
| --- | --- | --- | --- | --- | --- | --- |
| Shapiro-Wilk: clear | Delivery time is normally distributed. | Delivery time is not normally distributed. | 0.965823 | 2.17467e-09 | 0.05 | Reject H0: clear delivery times show evidence of non-normality. |
| Shapiro-Wilk: rain | Delivery time is normally distributed. | Delivery time is not normally distributed. | 0.982344 | 9.23174e-06 | 0.05 | Reject H0: rain delivery times show evidence of non-normality. |

Choice: Mann-Whitney U, because at least one normality test rejects H0. The comparison uses all clear and rain training orders.

| Test | H0 | H1 | Statistic | p-value | Alpha | Business decision |
| --- | --- | --- | --- | --- | --- | --- |
| Mann-Whitney U | Clear and rain delivery-time distributions are equal. | Clear and rain delivery-time distributions differ. | 5.21652e+06 | 3.26992e-65 | 0.05 | Reject H0: Delivery time differs by weather; consider weather when planning ETAs. |

Clear mean: 51.5229 minutes; rain mean: 57.4687 minutes.

Type I error: concluding that weather groups differ when they do not. Type II error: failing to detect a real difference between weather groups.

### Test 2 - City and delivery time

| Test | H0 | H1 | Statistic | p-value | Alpha | Business decision |
| --- | --- | --- | --- | --- | --- | --- |
| Kruskal-Wallis | All five city delivery-time distributions are equal. | At least one city distribution differs. | 2.99359 | 0.558898 | 0.05 | Fail to reject H0: There is insufficient evidence to distinguish delivery times across cities. |

### Test 3 - Payment mode and cancellation

| Test | H0 | H1 | Statistic | p-value | Alpha | Business decision |
| --- | --- | --- | --- | --- | --- | --- |
| Chi-square independence | Payment mode and cancellation are independent. | Payment mode and cancellation are associated. | 182.225 | 2.91723e-39 | 0.05 | Reject H0: Cancellation rates are associated with payment mode. |

Degrees of freedom: 3.

Observed frequencies:

| Payment mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| Payment mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.27 | 126.731 |
| cod | 1701.86 | 119.142 |
| upi | 4577.54 | 320.459 |
| wallet | 852.331 | 59.6689 |

Association does not establish causation: other order or customer factors may explain the difference.

### Task 8.4 - 95% confidence interval

| n | Mean (min) | Sample SD | Standard error | Lower | Upper | Alpha |
| --- | --- | --- | --- | --- | --- | --- |
| 9568 | 53.9166 | 14.5575 | 0.148825 | 53.6249 | 54.2083 | 0.05 |

Formula: mean +/- 1.96 * sample SD / sqrt(n). This is an interval estimate, not a hypothesis test against a specified null, so H0, H1 and p-value are not applicable.

If this sampling and interval procedure were repeated many times, approximately 95% of the resulting intervals would contain the true population mean delivery time.

All exploratory statistics and hypothesis tests above use the imputed training set only.
