# Model card · Delivery-time (ETA) regression

## Overview

| Item | Value |
|---|---|
| Purpose | Predict delivery time in minutes for an order at order time |
| Model | Lasso regression, alpha 0.01, inside a scikit-learn pipeline |
| Version | `eta-lasso-alpha-0.01-v1` |
| Artifact | `models/eta_pipeline.joblib` |
| Target | `delivery_time_min` |
| Task | Supervised regression |

## Intended use

The model estimates how long an order will take to arrive. It supports
customer-facing estimates and operations planning in this educational project.
It must not be used as the only basis for refunds, penalties or promises to real
customers. The data is synthetic and comes from the capstone generator (seed
2026), not from Zomato.

## Training data

- Training file: `data/train.csv` with 9,568 cleaned orders.
- Test file: `data/test.csv` with 2,392 orders.
- Split: stratified on cancellation, seed 42, created in Part A.
- Raw inputs: `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`,
  `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`,
  `promo_used`, plus restaurant lookup attributes from `data/restaurants.csv`.
- Engineered features: 20 features from `src/features.py` (`NUM` + `CAT`):
  items, order value, distance, preparation time, rider load, promo used,
  restaurant rating, average preparation time, price tier, hour, peak, cyclic
  hour terms, restaurant order frequency, rain-distance interaction, city,
  weather, payment mode, cuisine and distance band.
- Excluded fields: `order_id`, `customer_id`, restaurant ID as a direct model
  input, raw `order_ts`, `is_value_outlier`, `delivery_time_min`,
  `cancelled` and `refund_issued` (leakage register in `reports/partB_eta_model.md`).

## Metrics

Overall results on the held-out test set:

| Metric | Value |
|---|---:|
| RMSE (minutes) | 4.9176 |
| Baseline RMSE, constant training mean | 14.7496 |
| RMSE reduction vs baseline | 66.66% |
| MAE (minutes) | 3.5317 |
| R² | 0.8888 |

RMSE by city:

| City | Orders | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 4.6188 |
| Delhi | 450 | 4.7394 |
| Hyderabad | 426 | 4.9281 |
| Mumbai | 525 | 4.8216 |
| Pune | 473 | 5.4666 |

RMSE by distance band:

| Band | Orders | RMSE |
|---|---:|---:|
| short (≤ 3 km) | 950 | 3.5893 |
| medium (3, 7] km | 1,021 | 4.1990 |
| long (> 7 km) | 330 | 5.5860 |
| missing distance | 91 | 13.7905 |

The figures match `reports/partB_eta_model.md` and are reproduced by the Part B
pipeline.

## Limitations

- The data is synthetic and uses a random split, so results do not prove
  performance on real or future orders.
- The model is linear and assumes additive effects after encoding. Interactions
  exist only where explicitly engineered, such as rain × distance.
- Orders with missing distance have much higher error (RMSE 13.79) because the
  median imputation removes order-specific information.
- Smaller city groups have less stable estimates. The model assumes
  `prep_time_min` is a pre-order estimate and `rider_load` is available at
  checkout; later values would leak future information.
- The model has no calibrated per-order prediction interval. The logged ETA
  confidence is the global test R², not a per-request uncertainty.

## Ethical considerations

- Large errors on missing-distance orders could create unfair delivery promises.
  Use a wider buffer or a fallback message for those orders.
- Never use this model to punish riders or restaurants without human review.
- Monitor input drift and re-run release gates before any update.
- No customer or restaurant identifiers enter the model inputs, and prediction
  logs store no identifiers.
