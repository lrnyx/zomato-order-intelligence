# Zomato Order Intelligence Platform

IITP-AIML-2601 | AI/ML Capstone Project

This project uses the synthetic datasets supplied in the capstone assessment. It is an educational exercise, not an official Zomato system, and does not use real customer data or real Zomato policies.

## Project objective

Build a system that estimates delivery time, predicts cancellation risk, analyses customer behaviour, recommends restaurants and answers support questions using a policy knowledge base. The final system will expose the models through an API and include monitoring and responsible-AI checks.

## Project progress

| Part | Scope |
|---|---|
| A | Data cleaning, train-test split, preprocessing and statistical audit |
| B | ETA regression, cancellation classification and neural-network challenger (planned) |
| C | Customer segmentation, anomaly detection and recommendations (planned) |
| D | Support-ticket classification and retrieval-augmented generation (planned) |
| E | API, packaging, monitoring and responsible AI (planned) |

## Data dictionary

### `data/orders.csv` — raw orders

The raw file intentionally contains duplicates, missing values, inconsistent text and invalid values.

| Column | Meaning |
|---|---|
| `order_id` | Order identifier |
| `customer_id` | Customer identifier; joins to `customers.csv` |
| `restaurant_id` | Restaurant identifier; joins to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format |
| `city` | City, with inconsistent case, whitespace and the alternative spelling Bangalore |
| `items` | Number of items in an order |
| `order_value_inr` | Basket value in Indian rupees; some entries are formatted as text, e.g. `INR 1,240` |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of orders already assigned to the rider |
| `weather` | `clear`, `rain`, `heavy_rain` or the text `NA` for missing weather |
| `payment_mode` | Payment method |
| `promo_used` | Whether a promotion was used (0/1) |
| `delivery_time_min` | Delivery duration in minutes; regression target for Part B Stage 1 |
| `cancelled` | Cancellation indicator (0/1); classification target for Part B Stage 2 |
| `refund_issued` | Refund indicator (0/1), recorded after the order outcome |

### Other supplied datasets

| File | Columns and meaning |
|---|---|
| `restaurants.csv` | `restaurant_id`: identifier; `cuisine`: cuisine type; `rating`: restaurant rating; `avg_prep_min`: average preparation time in minutes; `price_tier`: price category (1–3). |
| `customers.csv` | `customer_id`: identifier; `city`: customer city; `monthly_orders`: order frequency; `avg_order_value_inr`: average basket value; `promo_share`: fraction of orders using promotions; `late_night_share`: fraction of late-night orders. Contains three hidden behavioural segments for Part C. |
| `interactions.csv` | `user_id`: rating-panel user identifier, not the customer identifier; `restaurant_id`: rated restaurant; `rating`: user rating (1–5). |
| `tickets.csv` | `ticket_id`: ticket identifier; `text`: complaint text; `category`: one of `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`. |
| `help_center.json` | 18 synthetic policy documents, each with `doc_id` and `text`. |
| `golden_set.json` | 16 evaluation questions with their `expected_doc_id` identifying the relevant policy document. |
| `anomaly_truth.csv` | `order_id` of the 120 injected abnormal baskets (25–39 items and INR 14,000–40,000). Used only for scoring anomaly detection in Part C. |

### Part A output datasets

| File | Meaning |
|---|---|
| `train.csv` | Cleaned training orders with IQR outlier flag; missing values retained for model pipelines |
| `test.csv` | Held-out cleaned test orders with the same training-derived outlier flag; missing values retained |
| `train_imputed.csv` | Training orders after median and weather-mode imputation |
| `test_imputed.csv` | Test orders imputed using training statistics only |

All four split files have the cleaned order columns and `is_value_outlier` (0/1). Extreme baskets are flagged, not removed or capped.

## Run the project

Use Python 3.12 (Python 3.11 is also supported by the assessment). Run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

| Command | Expected key output |
|---|---|
| `python data/generate_data.py` | 12,400 raw orders, 12,000 unique order IDs and 400 duplicates; eight supplied datasets generated. |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | 11,960 cleaned orders; 9,568 training and 2,392 test orders; zero missing values after imputation; join and NumPy agreement assertions pass. |

The Part A report is written to `reports/partA_data_audit.md`. All statistical results are computed by the script. The supplied generator uses seed 2026; the train-test split and random sampling use seed 42. The split is stratified on cancellation, and preprocessing statistics and exploratory tests use only the training set. Test data is reserved for final model evaluation in later parts.

Further reproduction commands and model results will be added as the remaining parts are implemented.
