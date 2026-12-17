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
