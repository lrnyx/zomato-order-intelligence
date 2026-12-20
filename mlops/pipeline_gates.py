"""Release gates for the ETA and cancellation-risk pipelines.

Each gate returns a pass/fail result with reasons. The script exits with a
non-zero status when any gate fails.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py
    PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import CAT, NUM

ROOT = Path(__file__).resolve().parents[1]
MIN_MINORITY_SHARE = 0.05


def gate_data_quality(train, eta_pipeline, min_minority_share=MIN_MINORITY_SHARE):
    reasons = []

    # Check the target is binary and complete.
    if "cancelled" not in train.columns:
        reasons.append("cancelled target column is missing")
    else:
        values = set(train["cancelled"].dropna().unique().tolist())
        if train["cancelled"].isna().any() or not values.issubset({0, 1}):
            reasons.append("cancelled target is not binary 0/1 without missing values")

    # Check the engineered feature list has the exact expected columns.
    features = eta_pipeline.named_steps["features"].transform(train)
    expected = NUM + CAT
    if list(features.columns) != expected or features.shape[1] != len(expected):
        reasons.append(
            f"feature count {features.shape[1]} does not match expected {len(expected)}"
        )

    # Check the fitted preprocessor produces the expected transformed width.
    preprocess = eta_pipeline.named_steps["preprocess"]
    transformed = preprocess.transform(features)
    expected_width = len(preprocess.get_feature_names_out())
    if transformed.shape[1] != expected_width:
        reasons.append(
            f"transformed feature count {transformed.shape[1]} does not match expected {expected_width}"
        )

    # Check no missing values remain after the pipeline's imputation.
    if not np.isfinite(np.asarray(transformed, dtype=float)).all():
        reasons.append("missing or non-finite values remain after pipeline imputation")

    # Check for constant engineered features.
    constant = [name for name in features.columns if features[name].nunique(dropna=False) <= 1]
    if constant:
        reasons.append("constant feature: " + ", ".join(constant))

    # Check minority-class share against the configurable threshold.
    if "cancelled" in train.columns and train["cancelled"].notna().all():
        share = float(train["cancelled"].value_counts(normalize=True).min())
        if share < min_minority_share:
            reasons.append(
                f"minority-class share {share:.4f} is below threshold {min_minority_share:.4f}"
            )
    return {"name": "data_quality", "passed": not reasons, "reasons": reasons}


def gate_model(test, eta_pipeline, cancel_pipeline, threshold):
    reasons = []
    actual_eta = test["delivery_time_min"].to_numpy()
    eta_pred = np.asarray(eta_pipeline.predict(test), dtype=float)
    rmse = float(np.sqrt(np.mean((actual_eta - eta_pred) ** 2)))
    # Use the training mean as the baseline constant prediction.
    train = pd.read_csv(ROOT / "data/train.csv")
    train_mean = float(train["delivery_time_min"].mean())
    baseline = float(np.sqrt(np.mean((actual_eta - train_mean) ** 2)))
    improvement = 1 - rmse / baseline if baseline > 0 else 0.0
    if improvement < 0.30:
        reasons.append(
            f"ETA RMSE improvement {improvement:.4f} is below 0.30 "
            f"(RMSE {rmse:.4f}, baseline {baseline:.4f})"
        )

    cancel_prob = np.asarray(cancel_pipeline.predict_proba(test)[:, 1], dtype=float)
    if not np.isfinite(cancel_prob).all():
        reasons.append("cancel-risk predicted probabilities contain NaN or non-finite values")
    y = test["cancelled"].to_numpy()
    positive_rate = float(y.mean())
    ap = float(average_precision_score(y, cancel_prob))
    if ap < 2 * positive_rate:
        reasons.append(
            f"cancel-risk average precision {ap:.4f} is below twice positive rate "
            f"{2 * positive_rate:.4f}"
        )
    return {
        "name": "model",
        "passed": not reasons,
        "reasons": reasons,
        "metrics": {
            "eta_rmse": rmse,
            "eta_baseline_rmse": baseline,
            "eta_improvement": improvement,
            "cancel_average_precision": ap,
            "cancel_positive_rate": positive_rate,
        },
    }


def gate_output(test, eta_pipeline, cancel_pipeline, threshold):
    reasons = []
    eta_pred = np.asarray(eta_pipeline.predict(test), dtype=float)
    if not (eta_pred > 0).all():
        reasons.append("ETA predictions contain values that are not positive")
    cancel_prob = np.asarray(cancel_pipeline.predict_proba(test)[:, 1], dtype=float)
    labels = (cancel_prob >= threshold).astype(int)
    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        reasons.append("cancel-risk labels are not only 0 or 1")
    return {"name": "output", "passed": not reasons, "reasons": reasons}


def run_gates(train_path, test_path, min_minority_share=MIN_MINORITY_SHARE):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    eta_pipeline = joblib.load(ROOT / "models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    threshold = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
    return [
        gate_data_quality(train, eta_pipeline, min_minority_share),
        gate_model(test, eta_pipeline, cancel_pipeline, threshold),
        gate_output(test, eta_pipeline, cancel_pipeline, threshold),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "data/train.csv"))
    parser.add_argument("--test", default=str(ROOT / "data/test.csv"))
    parser.add_argument("--min-minority-share", type=float, default=MIN_MINORITY_SHARE)
    args = parser.parse_args()
    results = run_gates(args.train, args.test, args.min_minority_share)
    failed = False
    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['name']} gate")
        for reason in result["reasons"]:
            print(f"  reason: {reason}")
        if "metrics" in result:
            for key, value in result["metrics"].items():
                print(f"  {key}: {value:.6f}")
        failed = failed or not result["passed"]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
