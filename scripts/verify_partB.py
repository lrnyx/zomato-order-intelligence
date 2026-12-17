"""Run from a fresh interpreter after training both trusted local models."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
raw = test.head()
log = pd.read_csv("experiments/experiment_log.csv")
assert list(log) == ("run_id model data_version params_json cv_rmse_mean cv_rmse_std "
                     "val_rmse test_rmse test_mae test_r2 notes").split()
digest = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
assert log.data_version.eq(digest).all()
assert len(log) >= 12 and log.run_id.is_unique
assert not log.duplicated(["model", "params_json"]).any()
assert np.isfinite(log[["cv_rmse_mean","cv_rmse_std","val_rmse"]]).all().all()
final = log.run_id.eq("FINAL")
assert final.sum() == 1 and final[log.cv_rmse_mean.idxmin()]
metrics = log[["test_rmse","test_mae","test_r2"]]
assert metrics[~final].isna().all().all() and np.isfinite(metrics[final]).all().all()
print(len(log), "distinct experiments, FINAL and hash verified", digest)
for name, report in [("eta","eta_model"), ("cancel","cancel_risk")]:
    path = Path(f"models/{name}_pipeline.joblib")
    content = Path(f"reports/partB_{report}.md").read_text()
    assert content and 0 < path.stat().st_size < 25_000_000
    model = joblib.load(path)
    assert isinstance(model[0], FunctionTransformer) and model[0].func is build_features
    assert model[0].kw_args == {"freq_counts":train.restaurant_id.value_counts().to_dict()}
    assert model[0].transform(raw.assign(restaurant_id=-1)).frequency.eq(0).all()
    output = model.predict(raw)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output, model.predict(raw.drop(columns=[
        "delivery_time_min","cancelled","refund_issued","is_value_outlier"])))
    print(name, path.stat().st_size, "bytes", output)
    if name == "eta":
        assert (output > 0).all()
        assert hashlib.sha256(path.read_bytes()).hexdigest() in content
        baseline = root_mean_squared_error(test.delivery_time_min, np.full(len(test),train.delivery_time_min.mean()))
        score = root_mean_squared_error(test.delivery_time_min, model.predict(test))
        np.testing.assert_allclose(score, log.loc[final,"test_rmse"].item())
        print("ETA improvement", 1-score/baseline)
        assert score <= 0.7*baseline
    else:
        t = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
        p = model.predict_proba(raw)
        assert ((p >= 0) & (p <= 1)).all() and np.isin(output,[0,1]).all()
        np.testing.assert_allclose(p.sum(axis=1),1)
        assert t in [i/100 for i in range(5,96)] and f"at {t:.2f}" in content
        print("Threshold", t, "probabilities", p[:,1])
        ap = average_precision_score(test.cancelled,model.predict_proba(test)[:,1])
        print("AP",ap,"gate",2*test.cancelled.mean())
        assert ap >= 2*test.cancelled.mean()
