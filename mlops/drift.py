"""Numeric KS tests and PSI drift checks for Part E.

Run from the repository root:
    PYTHONPATH=. python mlops/drift.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import CAT, NUM

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
MODEL_FEATURES = set(NUM + CAT)


def quantile_edges(reference):
    """Unique reference decile edges. Duplicate edges are dropped."""
    values = reference.dropna()
    edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
    return edges


def binned_shares(values, edges):
    """Return bin shares after clipping to the reference edge range."""
    clipped = np.clip(values.dropna().to_numpy(dtype=float), edges[0], edges[-1])
    codes = pd.cut(clipped, bins=edges, include_lowest=True, labels=False)
    counts = np.bincount(codes, minlength=len(edges) - 1)
    shares = counts / counts.sum()
    shares = np.where(shares == 0, 1e-4, shares)
    return shares


def psi_numeric(reference, actual):
    edges = quantile_edges(reference)
    expected = binned_shares(reference, edges)
    observed = binned_shares(actual, edges)
    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
    return psi, len(edges) - 1, edges


def psi_weather(reference, actual):
    ref = reference.fillna("missing")
    act = actual.fillna("missing")
    expected = np.array([(ref == c).mean() for c in WEATHER_CATEGORIES])
    observed = np.array([(act == c).mean() for c in WEATHER_CATEGORIES])
    expected = np.where(expected == 0, 1e-4, expected)
    observed = np.where(observed == 0, 1e-4, observed)
    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
    return psi


def drift_flag(psi):
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def shifted_test(test):
    """Copy test with distance + 4 and weather shifted to 25% heavy_rain."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    weather = shifted["weather"].fillna("missing")
    target = round(len(shifted) * 0.25)
    heavy = int((weather == "heavy_rain").sum())
    needed = target - heavy
    assert needed > 0
    candidates = np.flatnonzero((weather != "heavy_rain").to_numpy())
    rng = np.random.default_rng(42)
    chosen = rng.choice(candidates, size=needed, replace=False)
    shifted.loc[shifted.index[chosen], "weather"] = "heavy_rain"
    assert int((shifted["weather"].fillna("missing") == "heavy_rain").sum()) == target
    return shifted


def compare(reference, actual):
    rows = []
    for feature in NUMERIC_FEATURES:
        ref_values = reference[feature]
        act_values = actual[feature]
        ks = ks_2samp(ref_values.dropna(), act_values.dropna())
        psi, bins, _ = psi_numeric(ref_values, act_values)
        rows.append({
            "feature": feature,
            "type": "numeric",
            "model_feature": "model feature" if feature in MODEL_FEATURES else "not a model feature",
            "bins": bins,
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "psi": psi,
            "drift": drift_flag(psi),
        })
    psi = psi_weather(reference["weather"], actual["weather"])
    rows.append({
        "feature": "weather",
        "type": "categorical",
        "model_feature": "model feature" if "weather" in MODEL_FEATURES else "not a model feature",
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "psi": psi,
        "drift": drift_flag(psi),
    })
    return pd.DataFrame(rows)


def run_drift():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    shifted = shifted_test(test)
    return compare(train, test), compare(train, shifted)


if __name__ == "__main__":
    normal, shifted = run_drift()
    for title, table in [("Normal comparison: train vs test", normal),
                         ("Shifted comparison: train vs shifted test", shifted)]:
        print(f"## {title}")
        print(table.to_markdown(index=False, floatfmt=".4f"))
        print()
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    s = shifted_test(test)
    print("Shifted heavy_rain rows:", int((s["weather"].fillna("missing") == "heavy_rain").sum()))
    print("Shifted distance_km PSI:", f"{shifted.loc[shifted.feature=='distance_km','psi'].iloc[0]:.4f}")
