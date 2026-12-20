"""Fairness, oversight and privacy tables for Part E.

Run from the repository root:
    PYTHONPATH=. python mlops/responsible_ai.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
HIGH_RISK_THRESHOLD = 0.50

PRIVACY = {
    "restaurants.csv": {
        "restaurant_id": ("direct identifier", "Unique restaurant key can identify a restaurant."),
        "cuisine": ("non-identifying", "Cuisine category is a business attribute."),
        "rating": ("non-identifying", "Restaurant quality score is not personal data."),
        "avg_prep_min": ("non-identifying", "Restaurant preparation-time attribute."),
        "price_tier": ("non-identifying", "Restaurant price category."),
    },
    "customers.csv": {
        "customer_id": ("direct identifier", "Unique customer key directly links to one person."),
        "city": ("quasi-identifier", "City can narrow a person when combined with other fields."),
        "monthly_orders": ("quasi-identifier", "Behavioural count can help re-identify a customer."),
        "avg_order_value_inr": ("quasi-identifier", "Spending pattern is sensitive behavioural data."),
        "promo_share": ("quasi-identifier", "Promotion behaviour can help re-identify a customer."),
        "late_night_share": ("quasi-identifier", "Timing behaviour is sensitive behavioural data."),
    },
    "orders.csv": {
        "order_id": ("direct identifier", "Unique order key links to one transaction."),
        "customer_id": ("direct identifier", "Links an order to one customer."),
        "restaurant_id": ("quasi-identifier", "Links to a restaurant and can narrow the customer."),
        "order_ts": ("quasi-identifier", "Timestamp can be combined with other fields to re-identify."),
        "city": ("quasi-identifier", "City narrows the possible customer."),
        "items": ("non-identifying", "Order basket count without a person key."),
        "order_value_inr": ("quasi-identifier", "Unusual values can make an order distinctive."),
        "distance_km": ("quasi-identifier", "Delivery distance can help link an order to a location."),
        "prep_time_min": ("non-identifying", "Kitchen timing attribute."),
        "rider_load": ("non-identifying", "Dispatch load attribute."),
        "weather": ("non-identifying", "Weather category."),
        "payment_mode": ("quasi-identifier", "Payment method is a sensitive order attribute."),
        "promo_used": ("non-identifying", "Promotion flag without a person key."),
        "delivery_time_min": ("non-identifying", "Order outcome timing."),
        "cancelled": ("non-identifying", "Order outcome label."),
        "refund_issued": ("non-identifying", "Post-order resolution flag."),
    },
    "anomaly_truth.csv": {
        "order_id": ("direct identifier", "Identifies the abnormal order."),
    },
    "interactions.csv": {
        "user_id": ("direct identifier", "Panel user key, separate from customer_id."),
        "restaurant_id": ("quasi-identifier", "Rated restaurant can narrow the panel user."),
        "rating": ("quasi-identifier", "Rating behaviour can help re-identify a user."),
    },
    "tickets.csv": {
        "ticket_id": ("direct identifier", "Unique support-ticket key."),
        "text": ("quasi-identifier", "Free text may contain personal details in real data."),
        "category": ("non-identifying", "Ticket category label."),
    },
    "help_center.json": {
        "doc_id": ("non-identifying", "Policy document key."),
        "text": ("non-identifying", "Policy text with no customer data."),
    },
    "golden_set.json": {
        "question": ("non-identifying", "Synthetic evaluation question."),
        "expected_doc_id": ("non-identifying", "Policy reference key."),
    },
}


def fairness(test, pipeline, threshold):
    probability = pipeline.predict_proba(test)[:, 1]
    labels = test["cancelled"].to_numpy()
    flagged = (probability >= threshold).astype(int)
    rows = []
    for city in sorted(test["city"].dropna().unique()):
        mask = (test["city"] == city).to_numpy()
        y = labels[mask]
        f = flagged[mask]
        tp = int(((f == 1) & (y == 1)).sum())
        fn = int(((f == 0) & (y == 1)).sum())
        fp = int(((f == 1) & (y == 0)).sum())
        tn = int(((f == 0) & (y == 0)).sum())
        rows.append({
            "city": city,
            "orders": int(mask.sum()),
            "positives": int(y.sum()),
            "flagged": int(f.sum()),
            "selection_rate": float(f.mean()),
            "tpr": tp / (tp + fn) if tp + fn else np.nan,
            "fpr": fp / (fp + tn) if fp + tn else np.nan,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
        })
    table = pd.DataFrame(rows)
    selection = table["selection_rate"]
    tpr = table["tpr"]
    ratio = float(selection.min() / selection.max()) if selection.max() > 0 else 0.0
    summary = {
        "demographic_parity_difference": float(selection.max() - selection.min()),
        "equal_opportunity_difference": float(tpr.max() - tpr.min()),
        "selection_ratio": ratio,
        "selection_ratio_warning": ratio < 0.80,
    }
    return table, summary


def oversight(test, pipeline, threshold):
    probability = pipeline.predict_proba(test)[:, 1]
    labels = test["cancelled"].to_numpy()
    total = len(labels)
    definitions = [
        ("Low", probability < threshold, "No action"),
        ("Medium", (probability >= threshold) & (probability < HIGH_RISK_THRESHOLD),
         "Proactive confirmation message"),
        ("High", probability >= HIGH_RISK_THRESHOLD, "Human support call"),
    ]
    rows = []
    for name, mask, action in definitions:
        y = labels[mask]
        p = probability[mask]
        flagged = p >= threshold
        tp = int((flagged & (y == 1)).sum())
        fp = int((flagged & (y == 0)).sum())
        fn = int((~flagged & (y == 1)).sum())
        # Part B prices: INR 120 per missed cancellation and INR 15 per false alert.
        missed_cost = 120 * fn * 1000 / total
        false_alert_cost = 15 * fp * 1000 / total
        rows.append({
            "band": name,
            "probability_range": f"p < {threshold:.2f}" if name == "Low"
            else (f"{threshold:.2f} <= p < {HIGH_RISK_THRESHOLD:.2f}" if name == "Medium"
                  else f"p >= {HIGH_RISK_THRESHOLD:.2f}"),
            "action": action,
            "orders": int(mask.sum()),
            "orders_per_1000": float(mask.sum() * 1000 / total),
            "cancellations": int(y.sum()),
            "cancellations_per_1000": float(y.sum() * 1000 / total),
            "caught_cancellations": tp,
            "false_alerts": fp,
            "missed_cost_per_1000": float(missed_cost),
            "false_alert_cost_per_1000": float(false_alert_cost),
        })
    return pd.DataFrame(rows)


def privacy_table():
    """Check coverage of every column and JSON key, then return the classification."""
    rows = []
    for filename, fields in PRIVACY.items():
        path = ROOT / "data" / filename
        if filename.endswith(".csv"):
            observed = list(pd.read_csv(path, nrows=1).columns)
        else:
            data = json.loads(path.read_text())
            observed = sorted({key for item in data for key in item})
        missing = set(observed) - set(fields)
        extra = set(fields) - set(observed)
        if missing or extra:
            raise ValueError(f"{filename}: missing={missing}, extra={extra}")
        for field in observed:
            classification, reason = fields[field]
            rows.append({
                "file": filename,
                "field": field,
                "classification": classification,
                "reason": reason,
            })
    return pd.DataFrame(rows)


def cancel_segments(test, pipeline, threshold):
    probability = pipeline.predict_proba(test)[:, 1]
    labels = test["cancelled"].to_numpy()
    flagged = (probability >= threshold).astype(int)
    distance = pd.cut(test["distance_km"], [-np.inf, 3, 7, np.inf],
                      labels=["short", "medium", "long"]).astype(object).fillna("missing")
    rows = []
    for group_type, series in [("city", test["city"]), ("distance_band", distance)]:
        for name in sorted(series.dropna().unique()):
            mask = (series == name).to_numpy()
            y = labels[mask]
            f = flagged[mask]
            tp = int(((f == 1) & (y == 1)).sum())
            fp = int(((f == 1) & (y == 0)).sum())
            fn = int(((f == 0) & (y == 1)).sum())
            rows.append({
                "segment_type": group_type,
                "segment": name,
                "orders": int(mask.sum()),
                "positives": int(y.sum()),
                "average_precision": float(average_precision_score(y, probability[mask]))
                if y.sum() > 0 else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    test = pd.read_csv(ROOT / "data/test.csv")
    pipeline = joblib.load(ROOT / "models/cancel_pipeline.joblib")
    threshold = float(json.loads((ROOT / "models/cancel_threshold.json").read_text())["threshold"])
    fair, summary = fairness(test, pipeline, threshold)
    print("## Fairness")
    print(fair.to_markdown(index=False, floatfmt=".4f"))
    print()
    print(json.dumps(summary, indent=2))
    print("\n## Human oversight")
    print(oversight(test, pipeline, threshold).to_markdown(index=False, floatfmt=".1f"))
    print("\n## Cancellation model segments")
    print(cancel_segments(test, pipeline, threshold).to_markdown(index=False, floatfmt=".4f"))
    print("\n## Privacy")
    privacy = privacy_table()
    print(privacy.to_markdown(index=False))
    print("privacy rows:", len(privacy))
