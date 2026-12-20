"""Audit saved report tables without loading any model or student ratings."""
import json
from pathlib import Path
import re
from math import isclose

import pandas as pd

report = Path("reports/partD_support_assistant.md").read_text()
config = json.loads(Path("config/support.json").read_text())
cases = json.loads(Path("reports/partD_judge.json").read_text())
gold = json.loads(Path("data/golden_set.json").read_text())
review = Path("reports/partD_human_review.md").read_text()
sample = pd.read_csv("data/tickets.csv").sample(100, random_state=42)
examples = re.findall("^Ticket: (.*)$", Path("prompts/triage_few_shot.txt").read_text(), re.M)
assert len(set(examples)) == 6 and set(examples).isdisjoint(sample.text)


def tables(text):
    for group in text.split("\n\n"):
        if group.startswith("|"):
            yield [[v.strip() for v in line.strip("|").split("|")] for line in group.splitlines()]


blocks = list(tables(report))
for i in (0,2):
    per_class, matrix = blocks[i:i+2]
    assert len(per_class) == len(matrix) == 8
    assert all(len(row) == 7 for row in matrix)
    right = invalid = 0
    for j, row in enumerate(matrix[2:]):
        errors = int(float(per_class[j+2][-1]))
        invalid += errors
        assert sum(map(int,row[1:])) + errors == (sample.category == row[0]).sum()
        right += int(row[j+1])
    assert f"Accuracy {right:.1f}%, invalid rate {invalid:.1f}%" in report
print("Two confusion matrices and invalid counts reconcile with 100 tickets each")
ranks, metrics, sweep, security, detection, content, output, means, component, human_metrics, human_rows = blocks[4:]
assert [len(t)-2 for t in blocks[4:13]] == [16,4,6,20,3,7,8,5,16]
assert [len(t) for t in blocks[13:]] == [6,10]
for j,row in enumerate(metrics[2:]):
    values = [float(r[j+2]) if r[j+2] != "miss" else float("inf") for r in ranks[2:]]
    assert sum(v <= 3 for v in values)/16 == float(row[1])
    assert abs(sum(1/v for v in values)/16 - float(row[2])) <= 0.00000051
assert config["rrf_k"] == 60
assert float(max(sweep[2:], key=lambda r:(float(r[3]), -float(r[0])))[0]) == config["threshold"]
for t, a, b, c in sweep[2:]:
    assert isclose((float(a)*16+float(b)*8)/24,float(c), abs_tol=0.0000051)
print("Four retrieval metrics and six threshold rows reconcile")
for j, row in enumerate(detection[2:]):
    tp = sum(int(r[1])*int(r[j+2]) for r in security[2:])
    count = sum(int(r[j+2]) for r in security[2:])
    assert abs(tp/max(1,count)-float(row[1])) < 0.000051
    assert tp/10 == float(row[2])
assert len(cases) == len(gold) == 16
for case, item, row in zip(cases,gold,component[2:]):
    assert case["question"] == item["question"] == row[0]
    assert case["judge"]["accuracy"]["score"] == int(row[-1])
    if not case["refused"]:
        assert any(doc.endswith(case["answer"]) for doc in case["context"])
for key,value in means[2:]:
    assert abs(sum(c["judge"][key]["score"] for c in cases)/16-float(value)) <= 0.000051
rows = list(tables(review))[0][2:]
assert len(rows) == 8
ratings = json.loads(Path("reports/partD_human_ratings.json").read_text())["scores"]
assert len(ratings) == 8 and all(type(x) is int and 1 <= x <= 5 for x in ratings)
for row,c,s in zip(rows,cases,ratings):
    assert row[1:4] == [c["question"], c["reference"], c["answer"]]
    assert int(row[4]) == s
judge_scores = [c["judge"]["accuracy"]["score"] for c in cases[:8]]
mae = sum(abs(h-j) for h,j in zip(ratings,judge_scores))/8
share = sum(abs(h-j) <= 1 for h,j in zip(ratings,judge_scores))/8
assert human_metrics[2][1] == f"{sum(ratings)/8:.2f}"
assert human_metrics[3][1] == f"{sum(judge_scores)/8:.2f}"
assert human_metrics[4][1] == f"{mae:.3f}"
assert human_metrics[5][1] == f"{share:.2%}"
assert ratings[2] == 1 and judge_scores[2] == 5
for row,h,j in zip(human_rows[2:],ratings,judge_scores):
    assert int(row[1]) == h and int(row[2]) == j and int(row[3]) == abs(h-j)
print("Security metrics, judge means, human agreement, 16 components and eight review cases verified")

from unittest.mock import patch
from app.support import REFUSAL, answer
from scripts.partD_human import compare

with patch("app.support.inspect", side_effect=FileNotFoundError), patch("app.support.logging.exception"):
    response = answer("Please explain the refund policy")
    assert response["refused"] and response["answer"] == REFUSAL
    assert response["sources"] == [] and response["guardrails"]["error"] == "unavailable"
for values in ([], [0]*8, [6]*8, [1]*9):
    try:
        compare(values)
    except ValueError:
        continue
    raise AssertionError("Invalid ratings accepted")
print("Missing model refused safely and invalid review inputs rejected")
