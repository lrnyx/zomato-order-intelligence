"""Select on average precision, then minimize out-of-fold operating cost."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score as ap, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score as auc)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import pipeline, REGISTER, NUM, CAT

train = pd.read_csv("data/train.csv")
y = train.cancelled
counts = train.restaurant_id.value_counts().to_dict()
neg, pos = y.value_counts().sort_index()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Default": pipeline(LogisticRegression(random_state=42), counts, True),
    "Balanced": pipeline(LogisticRegression(class_weight="balanced", random_state=42), counts, True),
    "SMOTE": pipeline(LogisticRegression(random_state=42), counts, True, SMOTE(random_state=42)),
    "Forest": pipeline(RandomForestClassifier(n_estimators=150, max_depth=10,
        min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=4), counts),
    "XGB": pipeline(XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.05,
        scale_pos_weight=neg/pos, random_state=42, n_jobs=4), counts)
}
metrics = ["precision", "recall", "f1", "average_precision", "roc_auc"]
rows = []
for name, candidate in models.items():
    scores = cross_validate(candidate, train, y, cv=cv, scoring=metrics, error_score="raise")
    rows.append([name, *(scores["test_"+m].mean() for m in metrics),
                 scores["test_average_precision"].std()])
comparison = pd.DataFrame(rows, columns=["Model","Precision","Recall","F1","AP","ROC","AP SD"])
comparison = comparison.sort_values("AP", ascending=False).reset_index(drop=True)
print(comparison)
winner = comparison.Model[0]
chosen = models[winner]
oof = cross_val_predict(chosen, train, y, cv=cv, method="predict_proba")[:, 1]


def evaluate(labels, probabilities, threshold, check=False):
    predicted = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    if check:
        reference = precision_recall_fscore_support(labels, predicted, average="binary", zero_division=0)
        np.testing.assert_allclose([precision, recall, f1], reference[:3])
        print("Manual precision, recall and F1 passed", matrix.tolist())
    cost = (120 * fn + 15 * fp) * 1000 / len(labels)
    return dict(threshold=threshold, matrix=str(matrix.tolist()), precision=precision,
                recall=recall, F1=f1, cost=cost)


sweep = pd.DataFrame([evaluate(y, oof, i/100) for i in range(5, 96)])
optimum = sweep.loc[sweep.cost.idxmin()]
threshold = float(optimum.threshold)
Path("models").mkdir(exist_ok=True)
Path("models/cancel_threshold.json").write_text(json.dumps({"threshold": threshold}) + "\n")
chosen.fit(train, y)
path = Path("models/cancel_pipeline.joblib")
joblib.dump(chosen, path, compress=3)
size = path.stat().st_size
print(winner, threshold, size)
assert size < 25_000_000

test = pd.read_csv("data/test.csv")
truth = test.cancelled
risk = chosen.predict_proba(test)[:, 1]
operating = pd.DataFrame([evaluate(truth, risk, t) for t in (0.5, threshold)])
print(operating, ap(truth, risk), auc(truth, risk))
examples = test[["order_id"]].head().copy()
logistic = {}
for name in ["Default", "Balanced", "XGB"]:
    model = models[name]
    if name != winner:
        model.fit(train, y)
    if name != "XGB":
        prob = model.predict_proba(test)[:, 1]
        logistic[name] = evaluate(truth, prob, 0.5, True)
        examples[name+" probability"] = prob[:5]
        examples[name+" class"] = (prob[:5] >= 0.5).astype(int)

# Isolate the deliberately leaky demonstration from every production transformer.
clean = models["Default"][:-1]
def contaminated(data):
    return np.column_stack([clean.transform(data), data.refund_issued, data.delivery_time_min])


demo = LogisticRegression(random_state=42, max_iter=1000).fit(contaminated(train), y)
leaky_auc = auc(truth, demo.predict_proba(contaminated(test))[:, 1])

trees = []
gini = 1 - sum(y.value_counts(normalize=True)**2)
for label, settings in [("Full", {}), ("Pruned", dict(max_depth=4, min_samples_leaf=60))]:
    tree = pipeline(DecisionTreeClassifier(criterion="gini", random_state=42, **settings), counts)
    tree.fit(train, y)
    assert abs(tree[-1].tree_.impurity[0] - gini) < 1e-9
    print(label, "Gini passed", gini)
    a = ap(y, tree.predict_proba(train)[:, 1])
    b = ap(truth, tree.predict_proba(test)[:, 1])
    trees.append([label, a, b, a-b])
tree_table = pd.DataFrame(trees, columns=["Tree","Train AP","Test AP","Gap"])
rules = export_text(tree[-1], feature_names=list(tree[1].get_feature_names_out()),
                    max_depth=4, show_weights=True)

xgb = models["XGB"]
x = xgb[:-1].transform(test)
names = xgb[1].get_feature_names_out()
prob = xgb[-1].predict_proba(x)[:, 1]
margin = xgb[-1].predict(x, output_margin=True)
explainer = shap.TreeExplainer(xgb[-1])
values = np.asarray(explainer.shap_values(x), dtype=float)
base = float(np.asarray(explainer.expected_value).item())
global_effect = pd.Series(abs(values).mean(axis=0), index=names).nlargest(5)
print(global_effect)


features = xgb[0].transform(test)
details = []
for label, i in [("Highest", prob.argmax()), ("Near median", abs(prob-np.median(prob)).argmin()),
                 ("Lowest", prob.argmin())]:
    total = base + values[i].sum()
    diff = abs(total-margin[i])
    assert diff <= 1e-4
    print(label, "SHAP passed", diff)
    details.append(f"### {label} · order {test.order_id.iloc[i]}\n\n"
                   f"XGB risk score {prob[i]:.5%}. Base {base:.7f} plus all contributions "
                   f"{values[i].sum():+.7f} gives {total:.7f} versus raw log-odds "
                   f"{margin[i]:.7f} (absolute difference {diff:.2e}).\n")
    for j in np.argsort(-abs(values[i]))[:3]:
        key = names[j]
        field = key if key in NUM else next(c for c in CAT if key.startswith(c+"_"))
        observed = features[field].iloc[i]
        direction = "raised" if values[i,j] > 0 else "lowered"
        details.append(f"- {field.replace('_',' ')} of {observed if pd.notna(observed) else 'unknown (imputed)'} "
                       f"{direction} the cancellation score ({key} {values[i,j]:+.5f} log-odds).")
    details.append("")

gap = comparison.AP[0] - comparison.AP[1]
near = gap < comparison["AP SD"][:2].max()
classes = pd.DataFrame([dict(split=k, negatives=int((v==0).sum()), positives=int(v.sum()),
                             rate=v.mean(), dummy_accuracy=1-v.mean(), no_skill_AP=v.mean())
                        for k,v in [("Train",y),("Test",truth)]])
Path("reports/partB_cancel_risk.md").write_text(f"""# B2 · Cancellation risk | Laranya Kandula · IITP-AIML-2601

Draft for review. Check the business assumptions and express interpretations in your own words.

## Rare events

Positive means cancelled = 1. A constant negative decision gets credit for every completed order.

{classes.to_markdown(index=False,floatfmt=".6f")}

Accuracy can look high while missing every cancellation. ROC-AUC evaluates ranking
against all negatives, so a modest false-positive rate can still overwhelm operations.
PR-AUC here means average precision (AP), summing precision weighted by increments
in recall. It shows how many flagged orders are relevant as coverage grows.
The no-skill reference is prevalence.

{REGISTER}

For the leakage demonstration alone, adding the later refund decision and realized
delivery minutes to default logistic inputs gave test ROC-AUC {leaky_auc:.6f}.
Neither outcome exists at checkout. This score is ineligible for model selection.

## Five training comparisons

Same shuffled stratified five folds (seed 42). Means use default decisions for
precision, recall and F1 and continuous scores for ranking. SD is across folds.
SMOTE interpolates only transformed training rows inside the pipeline. Synthetic
dummy combinations may be fractional. XGB positive weight was {neg/pos:.5f}.

{comparison.to_markdown(index=False,floatfmt=".6f")}

{winner} won by mean AP. Gap {gap:.6f} versus runner-up is
{'a near-tie within one fold SD of at least one contender' if near else 'at least one fold SD for both contenders'}.
Fold variation is descriptive and cannot prove superiority.

## Logistic test diagnostics at 0.5

Matrices list [[TN, FP], [FN, TP]]. Cell-based precision, recall and F1 matched sklearn.
Cost uses INR per 1,000 orders.

{pd.DataFrame(logistic).T.to_markdown(floatfmt=".5f")}

{examples.to_markdown(index=False,floatfmt=".6f")}

## Operating point

For each threshold from 0.05 through 0.95 by 0.01, flag scores at or above the cutoff.
Minimize (120 × FN + 15 × FP) × 1000 / orders on out-of-fold training predictions,
breaking ties toward the lower threshold. Minimum INR {optimum.cost:.2f} at {threshold:.2f}.
The same folds informed model selection, so this estimate may be optimistic.

{operating.to_markdown(index=False,floatfmt=".5f")}

On test data the selected cutoff catches {int(operating.recall.iloc[1]*truth.sum()+0.5)}
cancellations. Review the false-alert workload before deployment. Test AP {ap(truth,risk):.6f}
versus twice prevalence {2*truth.mean():.6f} ({'pass' if ap(truth,risk)>=2*truth.mean() else 'fail'}),
ROC-AUC {auc(truth,risk):.6f}. Cost assumes fixed error prices and ignores intervention effectiveness.

## Gini tree diagnostic

Root impurity 1 − sum of squared class proportions = {gini:.12f}, verified within 1e-9.
Depth 4 and minimum 60 orders per leaf changed the train minus test gap
by {trees[1][-1]-trees[0][-1]:+.5f}. A smaller gap suggests less memorization.

{tree_table.to_markdown(index=False,floatfmt=".6f")}

Rules use standardized numeric values and encoded indicators. Weights count negatives then positives.

```text
{rules}
```

## XGBoost explanations

These explain the weighted XGB candidate only. Treat its scores as relative risk,
since class weighting can distort probabilities. Effects describe model associations,
without establishing causes. Mean absolute SHAP over test orders in log-odds

{global_effect.rename('Mean absolute SHAP').to_frame().to_markdown(floatfmt=".6f")}

{chr(10).join(details)}

The full training fit is in {path} ({size} bytes). Apply models/cancel_threshold.json
to predict_proba column 1. Never load untrusted joblib files.
""")
