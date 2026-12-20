# Decision records and risk register

## Decision records

### D1 · Use Lasso for delivery-time regression

- **Context:** Part B Stage 1 compared linear, regularised, tree, k-nearest
  neighbour and boosted models with five-fold cross-validation. The synthetic
  data has 9,568 training rows and clear linear effects such as distance and
  heavy rain.
- **Decision:** Select Lasso with alpha 0.01, the lowest cross-validation RMSE
  among the 81 logged configurations. Keep the preprocessing inside the saved
  pipeline.
- **Consequence:** Test RMSE is 4.9176 minutes versus a 14.7496 baseline, with
  MAE 3.5317 and R² 0.8888. The model is simple and explainable. It assumes
  additive effects and has high error on missing-distance orders.

### D2 · Keep logistic regression with threshold 0.10 for cancellation risk

- **Context:** Cancellations are rare (6.54% of training orders). Accuracy is
  misleading, so model selection used average precision. The business costs
  were set to INR 120 per missed cancellation and INR 15 per false alert.
- **Decision:** Keep default logistic regression and choose the 0.10 threshold
  from the out-of-fold cost sweep. Keep the neural challenger as an evaluated
  alternative, not as the deployed model.
- **Consequence:** Test AP is 0.335988 against a required 0.131271, and the
  estimated cost is INR 5,292.64 per 1,000 orders versus INR 7,261.71 at 0.50.
  Recall is higher but precision is low, so flags need human oversight.

### D3 · Use constrained extractive policy answers in Part D

- **Context:** The first support-assistant version refused 12 of 16 golden
  requests because generated paraphrases failed grounding checks. The local
  Qwen model sometimes copied policy text incorrectly.
- **Decision:** Constrain Qwen to choose `Yes` or `No` for the top retrieved
  policy. On `Yes`, show the original retrieved policy text verbatim. Keep the
  retrieval method, similarity threshold and guardrails unchanged.
- **Consequence:** Final refusals fell from 12 to 7 and exact reference quotes
  rose from 3 to 8 of 16. The automatic safety mean fell from 2.4375 to 1.9375.
  The independent student rating was 2.50/5 versus 3.50/5 from the automated
  judge on the same eight rows (3.5625/5 across all 16), so the assistant is not
  ready for unattended use.

### D4 · Serve the saved training pipelines through one API

- **Context:** Part E must prevent training-serving skew. The Part B pipelines
  already embed `build_features` and the frozen restaurant frequency counts.
- **Decision:** Load `models/eta_pipeline.joblib` and
  `models/cancel_pipeline.joblib` once at FastAPI startup and pass validated
  request rows through the same pipelines. Do not recompute features or
  frequency counts in the API.
- **Consequence:** API predictions match offline predictions within 1e-9 on
  five complete test rows. The service depends on `data/restaurants.csv` and
  must reload if the artifacts change.

### D5 · Store no identifiers in prediction logs

- **Context:** The prediction log needs only numeric outputs and timing for
  monitoring. Raw request rows contain customer-like and order-like fields.
- **Decision:** Write only timestamp, endpoint, model version, prediction,
  confidence and latency to `logs/predictions.jsonl`. Exclude raw request
  bodies, identifiers and keys, and keep the log directory in `.gitignore`.
- **Consequence:** The log has lower privacy risk and supports aggregate
  monitoring. Per-customer debugging is not possible from these logs and would
  need a separate access-controlled process.

### D6 · Use human-oversight bands instead of one alert threshold

- **Context:** The cost-optimal 0.10 threshold flags many orders (434 of 2,392
  test orders) and most flags are false alerts. The 0.50 boundary identifies a
  much smaller high-risk group.
- **Decision:** Map `p < 0.10` to no action, `0.10 ≤ p < 0.50` to a proactive
  confirmation message, and `p ≥ 0.50` to a human support call.
- **Consequence:** In the test set, per 1,000 orders this gives about 819 no
  action, 174 proactive messages and 8 human calls. It concentrates human
  effort on the highest-risk group while retaining automated alerts below it.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift changes model accuracy | Medium | High | Run `mlops/drift.py`; retrain when PSI is above 0.2 or remains in monitor band for three periods |
| Wrong policy quote in support assistant | High | High | Keep human review, refusal fallback and source display; do not deploy unattended |
| Human and judge scores disagree | High | Medium | Preserve both scores; Q3 disagreement is documented; add fresh questions |
| Rare-event instability in city segments | High | Medium | Report small positive counts, fairness metrics and human-oversight bands |
| Personal data leaks through tickets or logs | Low | High | No identifiers in logs; classify every field; mask output with existing guardrails |
| Alert fatigue from low precision | Medium | Medium | Use three oversight bands and monitor last-100 flag rate |
| Docker deployment needs local untracked assets | Medium | Medium | `docker-compose.yml` bind-mounts `.local_models/` (read-only) and `.chroma/` (read-write, because Chroma needs write access); all endpoints verified in Docker on arm64 macOS; on a new machine, download models and rebuild the index before startup. Without mounts, `/support/ask` fails safe with a refusal |
| Pinned dependencies drift or break | Low | Medium | Pinned `requirements.txt`, `pip check`, release gates before update |
| Git history does not meet the 8-day requirement | High | Medium | Document honestly; preserve existing history; do not backdate commits |
