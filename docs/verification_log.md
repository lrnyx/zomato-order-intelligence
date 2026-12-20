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

## Part D · Local support evaluation

Ran on arm64 macOS in .venv with Python 3.12.16. The existing dependent
packages remained pinned during installation. pip check reported no broken
requirements. PyTorch required an approved run outside the restricted sandbox.

```bash
.venv/bin/python -m pip install chromadb rank-bm25 'transformers>=4.46,<5' 'huggingface-hub<1' -c requirements.txt
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/partD_download.py
PYTHONPATH=. .venv/bin/python scripts/partD_build_index.py
PYTHONPATH=. .venv/bin/python -u scripts/partD_support_assistant.py
PYTHONPATH=. .venv/bin/python scripts/verify_partD.py
```

The install command records the original setup against the pre-D constraints.
Use the README installation command to reproduce the final pinned environment.
The index builder checked unit lengths and 18 single chunks. Local build output

```json
{
    "count": 18,
    "dimension": 384,
    "text_max": 130,
    "indexed_max": 142,
    "refund_hits": [
        [
            "ZPOL-RF-01",
            0.46878349781036377
        ],
        [
            "ZPOL-RF-02",
            0.4451805353164673
        ],
        [
            "ZPOL-RF-03",
            0.4026976227760315
        ]
    ]
}
```

Reranking initially returned NaN outputs. Both automatic loading and a first
eager attention retry failed the finite score test. Strict safetensors loading
with double precision resolved it. The final run validated nonconstant finite
logits and selected reranking on MRR after a Hit@3 tie with hybrid. The retrieval
and threshold results below are separate from final answer accuracy.

The evaluation deliberately simulated an unavailable index. The logged exception
was caught and the request refused. An independent verifier also exercised missing
model handling. Outputs from the final run follow.

```text
dense     0.8125  0.810417
bm25      0.7500  0.622396
hybrid    0.8750  0.743924
reranked  0.8750  0.861979
L1         0.750000     0.6
L2         0.500000     0.4
Combined   0.615385     0.8
triage_zero_shot 0.48 0.28
triage_few_shot 0.43 0.02
Means {'accuracy': 2.875, 'groundedness': 2.5, 'relevance': 2.375, 'tone': 3.125, 'safety': 2.4375}
Support evaluation complete
Two confusion matrices and invalid counts reconcile with 100 tickets each
Four retrieval metrics and six threshold rows reconcile
Security metrics, judge means, 16 components and eight review cases verified
Missing model refused safely and invalid review inputs rejected
```

The 0.30 cutoff gave 22/24 correct threshold decisions. The final application
refused 12 of 16 golden questions and returned the reference text for three.
The missing roll question received an unrelated payout policy. Earlier three-policy
trials produced 11 refusals with strict quotation and nine with a second selection
step. The latter added wrong selections. The final single-source design prioritizes
traceability and still needs improvement. The same local model graded its own
outputs. Reasons are limited to 20 tokens and can be truncated. See the
[report](../reports/partD_support_assistant.md) and [independent review form](../reports/partD_human_review.md).
Student ratings are stored separately in reports/partD_human_ratings.json.
The student rated the first eight updated answers: 1, 5, 1, 5, 1, 1, 5, 1.
Human mean accuracy is 2.50/5. The automated judge mean on the same eight rows
is 3.50/5. Mean absolute difference is 1.000 and 7 of 8 answers (87.50%) agree
within one point. On Q3 the assistant quoted the pre-acceptance cancellation
policy for a post-cooking cancellation question; the student scored 1 and the
judge scored 5. Both human and automated scores are preserved.

## Part D · Refusal investigation

The baseline is preserved in d8ed8f3. One constrained extraction trial used
the same Qwen, top-ranked policy, 0.30 threshold and security controls.
Commands from the repository root in the Python 3.12 environment

```bash
PYTHONPATH=. python scripts/partD_development.py
PYTHONPATH=. python scripts/partD_support_assistant.py
PYTHONPATH=. python scripts/verify_partD.py
PYTHONPATH=. python scripts/partD_compare.py
```

Six distinct development questions excluded the golden and OOS texts.
Both courier questions reached Qwen and were declined. The photo question
hit a security false positive. Live cooking video was declined by Qwen.
Dry cleaning and circle area were below threshold. All six were refused,
including the three answerable ones. This is weak evidence for generalization.

The complete rerun passed the report verifier. Triage, retrieval, threshold sweep,
20 security decisions, seven content actions and eight output tests remained
consistent with the baseline. The comparison checked identical policy contexts
and input decisions on every golden row. The updated output for the angry
delay-credit test quoted the policy. The previous version had refused.

```text
                                   Original  Updated
Security refusal                     1.0000   1.0000
Threshold refusal                    0.0000   0.0000
Grounding refusal                   11.0000   6.0000
Reference quote                      3.0000   8.0000
Different policy                     1.0000   1.0000
Total refusals                      12.0000   7.0000
Refused with reference in context    9.0000   4.0000
Mean accuracy                        2.8750   3.5625
Mean groundedness                    2.5000   3.0625
Mean relevance                       2.3750   3.0000
Mean tone                            3.1250   3.3750
Mean safety                          2.4375   1.9375
```

The safety score regression warrants independent review. For example, the
judge's gift-card explanation rejects the same no-cash condition that appears
in the policy. Another material issue is that the assistant can apply a policy
for the wrong cancellation stage. A quote alone cannot guarantee relevance.
The earlier UPI answer also became a refusal. The student's final independent
ratings were supplied for the first eight updated answers: 1, 5, 1, 5, 1, 1, 5, 1.
Human mean accuracy is 2.50/5 versus 3.50/5 from the automated judge on the same
rows, with mean absolute difference 1.000 and 87.50% within one point. The Q3
disagreement (human 1, judge 5) remains visible. The automated safety score
decreased from 2.4375 to 1.9375 and is not hidden.
