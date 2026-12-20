"""Verify Part E files, tables and key numbers without loading the LLM.

Run from the repository root:
    PYTHONPATH=. python scripts/verify_partE.py
"""
import json
from pathlib import Path

from mlops.drift import run_drift
from mlops.pipeline_gates import run_gates
from mlops.responsible_ai import cancel_segments, fairness, oversight, privacy_table

ROOT = Path(__file__).resolve().parents[1]
required = [
    "app/main.py", "tests/api_checks.py", "mlops/pipeline_gates.py",
    "mlops/monitoring.py", "mlops/drift.py", "mlops/responsible_ai.py",
    "scripts/partE_monitoring_demo.py", "scripts/verify_partE.py",
    "Dockerfile", ".dockerignore", "README.md",
    "docs/model_card_eta.md", "docs/model_card_cancel_risk.md",
    "docs/decisions.md", "docs/verification_log.md",
    "reports/partE_serving_and_responsible_ai.md",
]
for name in required:
    assert (ROOT / name).exists(), name
print("Part E files exist")

gitignore = (ROOT / ".gitignore").read_text()
for token in ("__pycache__/", ".venv/", ".chroma/", "logs/"):
    assert token in gitignore, token
dockerfile = (ROOT / "Dockerfile").read_text()
for token in ("python:3.12-slim", "WORKDIR /app", "requirements.txt",
              "download.pytorch.org/whl/cpu", "0.0.0.0", "8000", "COPY . ."):
    assert token in dockerfile, token
print("Ignore rules and Dockerfile elements present")

# Release gates must pass on the real data.
results = run_gates(ROOT / "data/train.csv", ROOT / "data/test.csv")
assert [r["name"] for r in results] == ["data_quality", "model", "output"]
assert all(r["passed"] for r in results), results
print("All three release gates pass on real data")

# Drift: normal has no feature above 0.2; shifted distance is above 0.2.
normal, shifted = run_drift()
assert (normal["psi"] <= 0.2).all()
assert normal.loc[normal.feature == "distance_km", "psi"].iloc[0] < 0.2
assert shifted.loc[shifted.feature == "distance_km", "psi"].iloc[0] > 0.2
assert set(normal["feature"]) == {
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
    "promo_used", "weather",
}
assert int(normal.loc[normal.feature == "promo_used", "bins"].iloc[0]) == 1
print("Drift tables reconcile: normal clean, shifted distance flagged")

# Responsible AI tables reconcile.
test = __import__("pandas").read_csv(ROOT / "data/test.csv")
pipeline = __import__("joblib").load(ROOT / "models/cancel_pipeline.joblib")
threshold = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
fair, summary = fairness(test, pipeline, threshold)
assert len(fair) == 5
assert set(fair["city"]) == {"Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"}
assert summary["selection_ratio_warning"] is True
assert abs(summary["selection_ratio"] - 0.689855) < 1e-6
bands = oversight(test, pipeline, threshold)
assert len(bands) == 3
assert abs(bands["orders_per_1000"].sum() - 1000) < 1e-9
cost = bands["missed_cost_per_1000"].sum() + bands["false_alert_cost_per_1000"].sum()
assert abs(cost - 5292.642) < 0.01, cost
segments = cancel_segments(test, pipeline, threshold)
assert len(segments) == 9
privacy = privacy_table()
assert len(privacy) == 38 and set(privacy["classification"]) <= {
    "direct identifier", "quasi-identifier", "non-identifying"
}
print("Fairness, oversight, segment and privacy tables reconcile")

report = (ROOT / "reports/partE_serving_and_responsible_ai.md").read_text()
for token in ("P50", "P95", "P99", "4.9036", "0.2326", "0.690", "0.1531",
              "5,292.6", "818.6", "173.5", "7.9", "1e-9", "422"):
    assert token in report, token
for card in ("docs/model_card_eta.md", "docs/model_card_cancel_risk.md"):
    text = (ROOT / card).read_text().lower()
    for section in ("intended use", "training data", "metrics", "limitations",
                    "ethical considerations"):
        assert section in text, (card, section)
decisions = (ROOT / "docs/decisions.md").read_text()
assert decisions.count("### D") >= 3 and "Risk register" in decisions
print("Report, model cards and decision records present with required sections")
print("Part E verification passed")
