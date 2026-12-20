"""Prediction logging and simple in-process monitoring metrics for Part E.

The JSONL log stores only fixed numeric and metadata fields. It never stores
request bodies, personal data or credentials.
"""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs/predictions.jsonl"


class PredictionMonitor:
    """Counters, a last-100 flag-rate gauge and a latency distribution."""

    def __init__(self, log_path=LOG_PATH):
        self.log_path = Path(log_path)
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flag_window = deque(maxlen=100)
        self.latencies_ms = []

    def record(self, endpoint, model_version, prediction, confidence, latency_ms,
               flag=None, error=False):
        if error:
            self.total_errors += 1
        else:
            self.total_predictions += 1
            if endpoint == "/predict/cancel-risk" and flag is not None:
                self.cancel_flag_window.append(int(flag))
        self.latencies_ms.append(float(latency_ms))
        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
        }
        if error:
            line["error"] = True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")

    @property
    def cancel_flag_rate_last_100(self):
        if not self.cancel_flag_window:
            return 0.0
        return sum(self.cancel_flag_window) / len(self.cancel_flag_window)

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {
            "count": len(self.latencies_ms),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "mean_ms": float(np.mean(self.latencies_ms)),
        }
