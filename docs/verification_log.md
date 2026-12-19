## Part B stages 1 and 2 · 2026-12-17

The README training and verification commands completed in the arm64 Python
3.12.16 virtual environment. pip check found no broken dependencies. Joblib
reported a physical core detection warning and fell back to logical cores.

- B1 rank with intercept passed at 32/32. CV selected Lasso. The fixed split
  produced validation RMSE 4.7789. Test improvement 66.66% exceeded 30%.
- B2 manual precision, recall and F1 matched sklearn for both logistic models.
  Both Gini roots matched 0.122291609574 within 1e-9. Absolute SHAP margin
  errors for high, median-nearest and low scores were 1.96e-7, 1.14e-8 and
  5.11e-7. Test AP 0.335988 exceeded 0.131271.
- Fresh interpreter output follows. Checks include schema, uniqueness, test
  metric isolation, model size, ETA digest, frozen frequencies, unseen IDs,
  threshold reload and unchanged predictions with outcome fields removed.

```text
81 distinct experiments, FINAL and hash verified 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
eta 3444 bytes [49.6974881  57.11083013 58.94965109 35.28996815 58.50679517]
ETA improvement 0.6665969963148295
cancel 3578 bytes [0 0 0 0 1]
Threshold 0.1 probabilities [0.0191177  0.20462813 0.01120934 0.00729538 0.5316025 ]
AP 0.33598792405910044 gate 0.13127090301003344
```

## B3 and Part C · 2026-12-19

Executed from the repository root using the existing arm64 Python 3.12.16 environment.

```bash
.venv/bin/python -m pip install torch
.venv/bin/pip check
PYTHONPATH=. .venv/bin/python scripts/partB3_neural_challenger.py
PYTHONPATH=. .venv/bin/python scripts/partC_customer_intelligence.py
PYTHONPATH=. .venv/bin/python scripts/verify_partB.py
```

- PyTorch 2.16.0 installed with no broken requirements. The sandbox aborted at
  torch import with Xbyak_aarch64. The approved run outside the sandbox completed.
  Part C used logical cores after a joblib physical core detection warning.
- [B3](../reports/partB_neural_challenger.md) verified 4,353 parameters by both
  methods, peak validation AP 0.2905286 at epoch 16, stop at 24 and maximum
  logit difference zero after loading models/cancel_mlp.pt (24,053 bytes).
  The test comparison reproduced B2 AP, ROC-AUC, cutoff and cost from the report.
  The original B1/B2 verifier passed again.
- [Part C](../reports/partC_customer_intelligence.md) evaluated K from 2 to 7.
  K=3 gave inertia 900.642647 and Dunn 0.334182. PCA sum passed within 1e-6.
  Z-score, IQR and 1% Isolation Forest achieved F1 of 1, 0.869565 and 0.975.
  At 0.5% and 2% contamination both F1 scores were 0.666667.
- Additional Python assertions checked a hand-sized Dunn example (3/4), unknown
  user and item fallbacks, the full 24-epoch sequence, peak epoch, and both
  recommendation word limits. All 15 restaurant IDs matched the supplied order,
  user 3 scores were all 4.0 and no previously rated restaurants appeared.
  RMSE 1.005450 was inside the diagnostic range and below 1.175105.
