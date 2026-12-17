"""Order-time inputs shared by ETA and cancellation models."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS = Path(__file__).resolve().parents[1] / "data/restaurants.csv"
NUM = "items order_value_inr distance_km prep_time_min rider_load promo_used rating avg_prep_min price_tier hour peak hour_sin hour_cos frequency rain_distance".split()
CAT = "city weather payment_mode cuisine band".split()


def bands(distance):
    return pd.cut(distance, [-np.inf, 3, 7, np.inf],
                  labels=["short", "medium", "long"]).astype(object)


def build_features(df, freq_counts):
    orders = df.join(pd.read_csv(RESTAURANTS).set_index("restaurant_id"),
                     on="restaurant_id", validate="many_to_one")
    hour = pd.to_datetime(orders.order_ts).dt.hour
    orders["hour"] = hour
    orders["peak"] = hour.between(19, 21).astype(int)
    orders["hour_sin"] = np.sin(hour * np.pi / 12)
    orders["hour_cos"] = np.cos(hour * np.pi / 12)
    orders["frequency"] = orders.restaurant_id.map(freq_counts).fillna(0)
    rain = orders.weather.str.contains("rain", na=False)
    orders["rain_distance"] = (orders.distance_km * rain).mask(orders.weather.isna())
    orders["band"] = bands(orders.distance_km)
    return orders[NUM + CAT]


def pipeline(model, freq_counts, linear=False, sampler=None):
    numeric = Pipeline([("median", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("mode", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="first" if linear else None,
                                 handle_unknown="ignore", sparse_output=False))])
    preprocess = ColumnTransformer([("num", numeric, NUM), ("cat", categorical, CAT)],
                                   verbose_feature_names_out=False)
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
             ("preprocess", preprocess)]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as SamplingPipeline
        return SamplingPipeline(steps + [("sample", sampler), ("model", model)])
    return Pipeline(steps + [("model", model)])


REGISTER = """## Order-time leakage register

| Excluded raw field | Reason |
|---|---|
| order_id | Unique key with no reusable signal |
| customer_id | Avoid memorizing individual customers |
| restaurant_id | Used only for metadata and training order counts |
| order_ts | Replaced by hour, evening peak (19–21 inclusive) and cyclic terms |
| is_value_outlier | Avoid dependence on prior dataset-level flagging |
| delivery_time_min | ETA target observed after fulfilment |
| cancelled | Classification target known after ordering |
| refund_issued | Downstream resolution |

We assume prep_time_min is a kitchen estimate and rider_load is a live dispatch snapshot.
Actual preparation duration or subsequent workload would leak future information.
Restaurant attributes must also be available at checkout. Counts are frozen once from
all training orders (unknown IDs get zero). They use no labels, but include validation
order volumes by design. Median and mode imputation, scaling and encoding are fitted
within training folds. Unknown categories encode as zeros."""
