"""Customer segmentation, order anomaly evaluation and rating recommendations."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemRatings



def dunn(x, labels):
    groups = [x[labels == i] for i in np.unique(labels)]
    separation = min(cdist(a, b).min() for a, b in combinations(groups, 2))
    diameter = max(pdist(group).max(initial=0) for group in groups)
    return separation / diameter


def segment():
    columns = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    customers = pd.read_csv("data/customers.csv")[columns]
    x = StandardScaler().fit_transform(customers)
    fits = {}
    scores = []
    for k in range(2, 8):
        fit = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        fits[k] = fit
        scores.append([k, fit.inertia_, dunn(x, fit.labels_)])
    table = pd.DataFrame(scores, columns=["K", "Inertia", "Dunn"]).set_index("K")
    # Maximum vertical gap below the line joining the endpoints of the inertia curve.
    inertia = table.Inertia
    table["Elbow gap"] = np.linspace(1, 0, len(table)) - (inertia-inertia.min())/np.ptp(inertia.to_numpy())
    combined = table["Elbow gap"]/table["Elbow gap"].max() + table.Dunn/table.Dunn.max()
    k = combined.idxmax()
    chosen = fits[k]
    groups = customers.groupby(chosen.labels_)
    profile = groups.mean()
    profile.insert(0, "Customers", groups.size())
    pca = PCA(n_components=4, random_state=42).fit(x)
    ratios = pca.explained_variance_ratio_
    assert abs(ratios.sum()-1) <= 1e-6
    variance = pd.DataFrame({"Ratio": ratios, "Cumulative": ratios.cumsum()}, index=range(1, 5))
    profile[["PC1", "PC2"]] = pca.transform(chosen.cluster_centers_)[:, :2]
    print(table, profile.to_string(), variance, sep="\n")
    actions = {
        profile.late_night_share.idxmax(): ("Late-night high spenders", "Reserve rider capacity near late-opening kitchens."),
        profile.promo_share.idxmax(): ("Frequent deal seekers", "Test a capped reward after repeat orders."),
        profile.monthly_orders.idxmin(): ("Occasional small baskets", "Offer a one-tap reorder of an affordable meal."),
    }
    assert set(actions) == set(profile.index)
    profile["Segment"] = [actions[i][0] for i in profile.index]
    profile["Action"] = [actions[i][1] for i in profile.index]
    return f"""## Customer segments

Standardized all four customer measures before Euclidean KMeans (10 starts, seed 42).
Dunn divides the closest cross-cluster point distance by the largest within-cluster diameter.
The elbow gap measures how far normalized inertia falls below the straight line joining the endpoints.

{table.to_markdown(floatfmt=".6f")}

Equal weight on each criterion divided by its maximum selects K={k}.
The largest elbow gap occurs at {table['Elbow gap'].idxmax()} and Dunn peaks at {table.Dunn.idxmax()}.
Inertia drops by {inertia[k-1]-inertia[k]:.2f} entering this solution and only
{inertia[k]-inertia[k+1]:.2f} on the next split. Further splits put some customers
from different groups very close together.

Original-unit means and projected standardized centroids

{profile.to_markdown(floatfmt=".5f")}

## Principal components

{variance.to_markdown(floatfmt=".7f")}

The ratios sum to {ratios.sum():.8f}. Retaining 95% needs {np.searchsorted(ratios.cumsum(),0.95)+1} components.
Two axes discard {1-ratios[:2].sum():.2%} of variation that may distinguish individual customers.
PCA maximizes linear variance without considering which behaviors predict response to an offer.
"""


def anomalies():
    orders = pd.concat([pd.read_csv(f"data/{split}.csv") for split in ("train", "test")],
                       ignore_index=True)
    assert orders.order_id.is_unique
    x = orders["items order_value_inr distance_km prep_time_min rider_load".split()]
    x = x.fillna(x.median())
    value = x.order_value_inr
    q1, q3 = value.quantile([0.25, 0.75])
    fence = 1.5 * (q3-q1)
    masks = {"Z-score": abs(zscore(value)) > 3, "IQR": ~value.between(q1-fence, q3+fence)}
    for rate in [0.005, 0.01, 0.02]:
        detector = IsolationForest(contamination=rate, random_state=42)
        masks[f"IF {rate}"] = detector.fit_predict(x) == -1

    truth = set(pd.read_csv("data/anomaly_truth.csv").order_id)
    assert truth <= set(orders.order_id)
    rows = []
    for method, mask in masks.items():
        ids = set(orders.loc[mask, "order_id"])
        tp = len(ids & truth)
        rows.append([method, len(ids), tp, tp/len(ids), tp/len(truth), 2*tp/(len(ids)+len(truth))])
    scores = pd.DataFrame(rows, columns=["Method","Flags","TP","Precision","Recall","F1"]).set_index("Method")
    print(scores)
    skew = pd.read_csv("data/train.csv").order_value_inr.skew()
    assert f"{skew:.6g}" in Path("reports/partA_data_audit.md").read_text()
    return scores, skew, len(orders), len(truth)


def recommend():
    ratings = pd.read_csv("data/interactions.csv")
    assert not ratings.duplicated(["user_id","restaurant_id"]).any()
    users, items = ratings.user_id.nunique(), ratings.restaurant_id.nunique()
    sparsity = 1 - len(ratings)/(users*items)
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    model = ItemRatings(train)
    baseline = root_mean_squared_error(test.rating, np.full(len(test), model.global_mean))
    estimates = [model.predict(row.user_id, row.restaurant_id) for row in test.itertuples()]
    rmse = root_mean_squared_error(test.rating, estimates)
    full = ItemRatings(ratings)
    rows = []
    for user in (1, 2, 3):
        results = full.recommend(user)
        seen = set(ratings.loc[ratings.user_id == user, "restaurant_id"])
        ids = {item for item, _ in results}
        assert len(ids) == 5 and ids.isdisjoint(seen)
        rows.extend((user, rank, item, score) for rank, (item, score) in enumerate(results, 1))
    table = pd.DataFrame(rows, columns=["User","Rank","Restaurant","Rating"])
    print(sparsity, baseline, rmse, table, sep="\n")
    return f"""## Restaurant ratings

Interaction user_id is independent of customer_id. With {len(ratings)} ratings across
{users} observed users and {items} restaurants, {sparsity:.4%} of cells are empty.
A random 20% holdout (seed 42) reserved {len(test)} ratings. Only the other
{len(train)} supplied user and global means, the matrix and item similarities.

Global mean RMSE **{baseline:.6f}**, item-based RMSE **{rmse:.6f}** rating points.
User baselines capture different rating habits. Similar items supply personalized
adjustments, but sparsity limits overlap and makes some similarities unreliable.
These two changes together reduced RMSE by {baseline-rmse:.6f}.

Subtract each user's mean and fill unseen entries with zero for item cosine similarity.
Use up to ten positively similar rated items, breaking ties by smaller restaurant ID.
Add the weighted centered rating divided by total absolute weight to the user mean.
Without neighbors use the user mean, and for unseen users use the global mean.

### Full-data refit

Exclude every previously rated item. Sort by descending six-decimal prediction,
then ascending restaurant ID. Tied predictions give no evidence of a preference among those items.

{table.to_markdown(index=False,floatfmt=(".0f",".0f",".0f",".6f"))}
"""


def main():
    segments = segment()
    scores, skew, orders, truth = anomalies()
    report = f"""# Part C · Customer intelligence

Laranya Kandula · IITP-AIML-2601 · Review segment names and recommendations before submission.

{segments}

## Anomaly detection

Combined {orders} cleaned orders across both splits for this independent unsupervised
analysis. Median imputation covered items, order value, distance, preparation time and
rider load. Isolation Forest used all five inputs with seed 42. The two univariate
rules used absolute population z-score above 3 and values outside the 1.5 IQR fences.
Only after fitting did we match flagged order IDs against all {truth} injected IDs.

{scores.iloc[:3].to_markdown(floatfmt=".6f")}

### Isolation Forest sensitivity

{scores.iloc[2:].to_markdown(floatfmt=".6f")}

Increasing contamination from 0.5% to 2% expands the alert list and trades precision
for recall. At 1%, the forest missed {truth-scores.loc['IF 0.01','TP']} injections.

### Deployment recommendation

Use the z-score rule for review of these extreme value spikes. It caught
{scores.loc['Z-score','TP']} injections with {scores.loc['Z-score','Flags']-scores.loc['Z-score','TP']}
false alarms, with less review work than IQR. Part A training order-value skewness
was {skew:.6g}. Strong right skew makes symmetric cutoffs unreliable. Extreme
orders pull the mean upward and inflate the standard deviation, potentially hiding
smaller anomalies. Validate on later real orders before automating interventions.
Monitor the forest separately for unusual combinations with ordinary order values.

{recommend()}"""
    Path("reports/partC_customer_intelligence.md").write_text(report)


if __name__ == "__main__":
    main()
