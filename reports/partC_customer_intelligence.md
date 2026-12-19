# Part C · Customer intelligence

Laranya Kandula · IITP-AIML-2601 · Review segment names and recommendations before submission.

## Customer segments

Standardized all four customer measures before Euclidean KMeans (10 starts, seed 42).
Dunn divides the closest cross-cluster point distance by the largest within-cluster diameter.
The elbow gap measures how far normalized inertia falls below the straight line joining the endpoints.

|   K |     Inertia |     Dunn |   Elbow gap |
|----:|------------:|---------:|------------:|
|   2 | 3587.042519 | 0.174048 |    0.000000 |
|   3 |  900.642647 | 0.334182 |    0.720054 |
|   4 |  811.790502 | 0.010842 |    0.550484 |
|   5 |  741.751326 | 0.013770 |    0.374472 |
|   6 |  702.148664 | 0.028165 |    0.188035 |
|   7 |  667.213076 | 0.028165 |    0.000000 |

Equal weight on each criterion divided by its maximum selects K=3.
The largest elbow gap occurs at 3 and Dunn peaks at 3.
Inertia drops by 2686.40 entering this solution and only
88.85 on the next split. Further splits put some customers
from different groups very close together.

Original-unit means and projected standardized centroids

|    |   Customers |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |      PC1 |      PC2 | Segment                  | Action                                             |
|---:|------------:|-----------------:|----------------------:|--------------:|-------------------:|---------:|---------:|:-------------------------|:---------------------------------------------------|
|  0 |         338 |          5.07598 |             647.26793 |       0.15012 |            0.40160 |  1.43396 |  2.23046 | Late-night high spenders | Reserve rider capacity near late-opening kitchens. |
|  1 |         842 |          3.06304 |             280.61848 |       0.10084 |            0.05445 | -1.51058 |  0.03981 | Occasional small baskets | Offer a one-tap reorder of an affordable meal.     |
|  2 |         620 |          9.00789 |             421.31381 |       0.45079 |            0.09742 |  1.26972 | -1.27002 | Frequent deal seekers    | Test a capped reward after repeat orders.          |

## Principal components

|    |     Ratio |   Cumulative |
|---:|----------:|-------------:|
|  1 | 0.5341053 |    0.5341053 |
|  2 | 0.4045735 |    0.9386788 |
|  3 | 0.0336991 |    0.9723779 |
|  4 | 0.0276221 |    1.0000000 |

The ratios sum to 1.00000000. Retaining 95% needs 3 components.
Two axes discard 6.13% of variation that may distinguish individual customers.
PCA maximizes linear variance without considering which behaviors predict response to an offer.


## Anomaly detection

Combined 11960 cleaned orders across both splits for this independent unsupervised
analysis. Median imputation covered items, order value, distance, preparation time and
rider load. Isolation Forest used all five inputs with seed 42. The two univariate
rules used absolute population z-score above 3 and values outside the 1.5 IQR fences.
Only after fitting did we match flagged order IDs against all 120 injected IDs.

| Method   |      Flags |         TP |   Precision |   Recall |       F1 |
|:---------|-----------:|-----------:|------------:|---------:|---------:|
| Z-score  | 120.000000 | 120.000000 |    1.000000 | 1.000000 | 1.000000 |
| IQR      | 156.000000 | 120.000000 |    0.769231 | 1.000000 | 0.869565 |
| IF 0.005 |  60.000000 |  60.000000 |    1.000000 | 0.500000 | 0.666667 |

### Isolation Forest sensitivity

| Method   |      Flags |         TP |   Precision |   Recall |       F1 |
|:---------|-----------:|-----------:|------------:|---------:|---------:|
| IF 0.005 |  60.000000 |  60.000000 |    1.000000 | 0.500000 | 0.666667 |
| IF 0.01  | 120.000000 | 117.000000 |    0.975000 | 0.975000 | 0.975000 |
| IF 0.02  | 240.000000 | 120.000000 |    0.500000 | 1.000000 | 0.666667 |

Increasing contamination from 0.5% to 2% expands the alert list and trades precision
for recall. At 1%, the forest missed 3 injections.

### Deployment recommendation

Use the z-score rule for review of these extreme value spikes. It caught
120 injections with 0
false alarms, with less review work than IQR. Part A training order-value skewness
was 10.5778. Strong right skew makes symmetric cutoffs unreliable. Extreme
orders pull the mean upward and inflate the standard deviation, potentially hiding
smaller anomalies. Validate on later real orders before automating interventions.
Monitor the forest separately for unusual combinations with ordinary order values.

## Restaurant ratings

Interaction user_id is independent of customer_id. With 19694 ratings across
2996 observed users and 80 restaurants, 91.7832% of cells are empty.
A random 20% holdout (seed 42) reserved 3939 ratings. Only the other
15755 supplied user and global means, the matrix and item similarities.

Global mean RMSE **1.175105**, item-based RMSE **1.005450** rating points.
User baselines capture different rating habits. Similar items supply personalized
adjustments, but sparsity limits overlap and makes some similarities unreliable.
These two changes together reduced RMSE by 0.169655.

Subtract each user's mean and fill unseen entries with zero for item cosine similarity.
Use up to ten positively similar rated items, breaking ties by smaller restaurant ID.
Add the weighted centered rating divided by total absolute weight to the user mean.
Without neighbors use the user mean, and for unseen users use the global mean.

### Full-data refit

Exclude every previously rated item. Sort by descending six-decimal prediction,
then ascending restaurant ID. Tied predictions give no evidence of a preference among those items.

|   User |   Rank |   Restaurant |   Rating |
|-------:|-------:|-------------:|---------:|
|      1 |      1 |           71 | 2.469076 |
|      1 |      2 |           58 | 2.343936 |
|      1 |      3 |           56 | 2.288605 |
|      1 |      4 |           46 | 2.282392 |
|      1 |      5 |            6 | 2.278685 |
|      2 |      1 |           42 | 4.781524 |
|      2 |      2 |           68 | 4.723649 |
|      2 |      3 |           10 | 4.698831 |
|      2 |      4 |            8 | 4.680101 |
|      2 |      5 |           59 | 4.644614 |
|      3 |      1 |            1 | 4.000000 |
|      3 |      2 |           11 | 4.000000 |
|      3 |      3 |           12 | 4.000000 |
|      3 |      4 |           13 | 4.000000 |
|      3 |      5 |           14 | 4.000000 |
