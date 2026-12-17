"""Compare ETA models, lock the CV winner and evaluate once."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import root_mean_squared_error as rmse, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import CAT, REGISTER, bands, pipeline

train = pd.read_csv("data/train.csv")
y = train.delivery_time_min
counts = train["restaurant_id"].value_counts().to_dict()
version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
fit, val = train_test_split(train, test_size=0.2, random_state=42)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
runs = []
candidates = []


def compare(name, model, grid, linear=False, randomized=False):
    base = pipeline(model, counts, linear)
    options = dict(cv=cv, scoring="neg_root_mean_squared_error", error_score="raise",
                   refit=False)
    params = {"model__" + key: values for key, values in grid.items()}
    if randomized:
        search = RandomizedSearchCV(base, params, n_iter=20, random_state=42, **options)
    else:
        search = GridSearchCV(base, params, **options)
    results = search.fit(train, y).cv_results_
    for i, setting in enumerate(results["params"]):
        candidate = clone(base).set_params(**setting)
        candidate.fit(fit, fit.delivery_time_min)
        score = rmse(val.delivery_time_min, candidate.predict(val))
        label = {k.removeprefix("model__"): v for k, v in setting.items()}
        runs.append(dict(run_id=f"R{len(runs)+1:03}", model=name, data_version=version,
                         params_json=json.dumps(label), cv_rmse_mean=-results["mean_test_score"][i],
                         cv_rmse_std=results["std_test_score"][i], val_rmse=score,
                         test_rmse=None, test_mae=None, test_r2=None,
                         notes="Search parameters only. Fixed settings in B1 script."))
        candidates.append(clone(candidate))
    print(name, -search.best_score_, search.best_params_, flush=True)
    return clone(base).set_params(**search.best_params_)


ols = compare("OLS", LinearRegression(), {}, True).fit(train, y)
design = np.column_stack([np.ones(len(train)), ols[:-1].transform(train)])
rank = np.linalg.matrix_rank(design)
print("Rank", rank, "expected", design.shape[1])
assert rank == design.shape[1]
compare("KNN", KNeighborsRegressor(), {"n_neighbors": list(range(3, 32, 2))})
alpha = {"alpha": np.logspace(-4, 1, 11).tolist()}
compare("Ridge", Ridge(), alpha, True)
lasso = compare("Lasso", Lasso(random_state=42), alpha, True).fit(train, y)
compare("ElasticNet", ElasticNet(random_state=42), {**alpha, "l1_ratio": [0.3, 0.7]}, True)
forest = compare("RF", RandomForestRegressor(n_estimators=80, max_depth=12,
                 min_samples_leaf=6, oob_score=True, random_state=42, n_jobs=4), {})
xgb = compare("XGB", XGBRegressor(random_state=42, n_jobs=4),
              dict(max_depth=[2, 3, 4, 5], learning_rate=[0.04, 0.08, 0.12],
                   n_estimators=[100, 200, 350], subsample=[0.8, 1.0]), randomized=True)

log = pd.DataFrame(runs)
winner = log.cv_rmse_mean.idxmin()
final = candidates[winner].fit(train, y)
path = Path("models/eta_pipeline.joblib")
path.parent.mkdir(exist_ok=True)
joblib.dump(final, path, compress=3)
size = path.stat().st_size
print(path, size)
assert size < 25_000_000

# Diagnostics use the same holdout, independently of selection.
forest.fit(fit, fit.delivery_time_min)
rf = forest[-1]
names = forest[1].get_feature_names_out()
xval = forest[:-1].transform(val)
perm = permutation_importance(rf, xval, val.delivery_time_min, random_state=42,
                              scoring="neg_root_mean_squared_error", n_repeats=5)
early = clone(xgb).set_params(model__early_stopping_rounds=20, model__n_estimators=1000)
transform = early[:-1]
xfit = transform.fit_transform(fit, fit.delivery_time_min)
early[-1].fit(xfit, fit.delivery_time_min,
              eval_set=[(transform.transform(val), val.delivery_time_min)], verbose=False)

test = pd.read_csv("data/test.csv")
actual = test.delivery_time_min
baseline = rmse(actual, np.full(len(test), y.mean()))
pred = final.predict(test)
error = actual - pred
score = rmse(actual, pred)
gain = 100 * (1 - score/baseline)
mae, r2 = mean_absolute_error(actual, pred), r2_score(actual, pred)
log.loc[winner, ["run_id", "test_rmse", "test_mae", "test_r2"]] = ["FINAL", score, mae, r2]
Path("experiments").mkdir(exist_ok=True)
log.to_csv("experiments/experiment_log.csv", index=False)
print(log.loc[winner], "gain", gain)


def segments(groups):
    rows = []
    for group, residual in error.groupby(groups):
        rows.append([group, len(residual), np.sqrt(np.mean(residual**2)), residual.std()])
    return pd.DataFrame(rows, columns=["Group", "Orders", "RMSE", "Residual SD"]).set_index("Group")


cities = segments(test.city)
distance = segments(bands(test.distance_km).fillna("missing")).loc[["short", "medium", "long", "missing"]]
worst = pd.concat([cities, distance]).RMSE.idxmax()
spread = distance["Residual SD"].iloc[:3]
linear_names = ols[1].get_feature_names_out()
coef = pd.Series(ols[-1].coef_, index=linear_names)
top = coef.loc[coef.abs().nlargest(3).index]
zeros = linear_names[lasso[-1].coef_ == 0]
refs = dict(zip(CAT, [str(c[0]) for c in ols[1].named_transformers_["cat"][-1].categories_]))
results = log[["model", "params_json", "cv_rmse_mean", "cv_rmse_std"]]
best = results.loc[results.groupby("model").cv_rmse_mean.idxmin()].sort_values("cv_rmse_mean")
Path("reports/partB_eta_model.md").write_text(f"""# B1 · Delivery time | Laranya Kandula · IITP-AIML-2601

Draft. Review interpretations and rewrite in your own words before submitting.

Supervised regression predicts delivery_time_min. RMSE penalizes large misses more heavily.
The constant training mean of {y.mean():.3f} minutes gives test RMSE {baseline:.4f}.
The lowest five-fold mean RMSE selected {log.loc[winner,'model']} before test access.
After full refitting its test RMSE was {score:.4f} minutes, a {gain:.2f}% reduction
against a 30% target ({'pass' if gain >= 30 else 'fail'}). MAE {mae:.4f} minutes is the
average absolute miss. R² {r2:.4f} measures variance explained relative to the test mean.

{REGISTER}

## Training comparison

Shuffled KFold (seed 42), exhaustive grids except 20 random XGB configurations.
The shared 20% holdout overlaps CV and serves only as a diagnostic.
Best per family in minutes (fold population SD included)

{best.to_markdown(index=False,floatfmt=".6f")}

## Linear effects

Rank with intercept {rank}/{design.shape[1]}. Largest absolute OLS coefficients

{top.rename('Minutes').to_frame().to_markdown(floatfmt=".4f")}

Holding other encoded inputs fixed, add the signed minutes per training standard
deviation for numeric inputs, or for switching a dummy on from its reference.
Related terms such as rain distance can move together in real orders.
Dropped references are {refs}.
Lasso set {len(zeros)} coefficients exactly to zero ({', '.join(zeros) or 'none'}).
A zero dummy adds no separate shift versus its reference. The L1 penalty has a
corner at zero that allows exact removal. Smooth squared L2 usually shrinks effects continuously.

## Ensemble checks

Forest OOB R² {rf.oob_score_:.4f}, validation R² {forest.score(val,val.delivery_time_min):.4f}.
Training impurity reduction can favor inputs with many possible splits.
Permutation measures validation RMSE increase in minutes after shuffling an encoded
column. Correlated substitutes can mask importance and shuffled dummies can be unrealistic.

{pd.Series(rf.feature_importances_,index=names,name='Impurity share').nlargest(5).to_frame().to_markdown()}

{pd.Series(perm.importances_mean,index=names,name='Permutation').nlargest(5).to_frame().to_markdown()}

Separate XGB diagnostic using the CV-best XGB settings with a 1000-round cap and
20-round patience reached zero-based best iteration {early[-1].best_iteration}
(validation RMSE {early[-1].best_score:.4f}). Only the 80% subset fitted its transformers.

## Test residuals

Actual minus forecast, mean {error.mean():.4f} and sample SD {error.std():.4f} minutes.
Positive errors mean the order took longer than promised.

{cities.to_markdown(floatfmt=".4f")}

Short ≤3 km, medium (3,7] km, long >7 km. Missing original distances are separate.

{distance.to_markdown(floatfmt=".4f")}

Spread {'increases monotonically' if spread.is_monotonic_increasing else 'does not increase monotonically'}
across observed bands ({' → '.join(f'{s:.2f}' for s in spread)} minutes).
Highest segment RMSE occurs in **{worst}**. Treat these promises with extra caution.
Imputation loses order-specific information. Small groups have uncertain estimates
and random splits on synthetic data cannot establish future performance.

## Saved pipeline

{path} · {size} bytes · SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}

Keep the restaurant lookup available. Never load untrusted joblib files.

## All CV configurations

{results.to_markdown(index=False,floatfmt=".6f")}
""")
