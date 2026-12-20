"""Send 200 simulated prediction requests and report Part E monitoring metrics.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_monitoring_demo.py
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import pandas as pd

from app.main import MONITOR, RAW_INPUTS, app
from mlops.monitoring import PredictionMonitor

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs/predictions.jsonl"
if LOG_PATH.exists():
    LOG_PATH.unlink()
MONITOR.total_predictions = 0
MONITOR.total_errors = 0
MONITOR.cancel_flag_window.clear()
MONITOR.latencies_ms.clear()

test = pd.read_csv(ROOT / "data/test.csv")
complete = test.dropna(subset=RAW_INPUTS)
complete = complete[complete.weather.isin(["clear", "rain", "heavy_rain"])]
payloads = []
for _, row in complete.head(5).iterrows():
    payloads.append({
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": float(row["rider_load"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    })

with TestClient(app) as client:
    for i in range(200):
        endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        response = client.post(endpoint, json=payloads[i % 5])
        assert response.status_code == 200, response.text

stats = MONITOR.latency_percentiles()
print(f"total_predictions: {MONITOR.total_predictions}")
print(f"total_errors: {MONITOR.total_errors}")
print(f"cancel_flag_rate_last_100: {MONITOR.cancel_flag_rate_last_100:.4f}")
print(
    "latency_ms: "
    f"P50={stats['p50_ms']:.3f} P95={stats['p95_ms']:.3f} "
    f"P99={stats['p99_ms']:.3f} mean={stats['mean_ms']:.3f} count={stats['count']}"
)

# Verify that the error counter works without touching the main log.
with TemporaryDirectory() as tmp:
    probe = PredictionMonitor(Path(tmp) / "probe.jsonl")
    probe.record("/predict/eta", "test", None, None, 1.0, error=True)
    assert probe.total_errors == 1 and probe.total_predictions == 0
print("error counter check: passed")

lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
assert len(lines) == 200, len(lines)
print("20 sample JSONL lines:")
for line in lines[:20]:
    print(line)
