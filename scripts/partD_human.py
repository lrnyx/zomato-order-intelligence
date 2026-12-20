"""Compare eight student accuracy ratings, in review table order.

Ratings are stored separately in reports/partD_human_ratings.json so that
rerunning the Part D evaluation cannot erase the student's independent scores.
"""
import argparse
import json
from pathlib import Path

RATINGS = Path("reports/partD_human_ratings.json")
JUDGE = Path("reports/partD_judge.json")


def compare(scores):
    if len(scores) != 8 or any(type(s) is not int or not 1 <= s <= 5 for s in scores):
        raise ValueError("Supply eight integer scores from 1 through 5")
    results = json.loads(JUDGE.read_text())
    differences = [abs(s-results[i]["judge"]["accuracy"]["score"]) for i,s in enumerate(scores)]
    return sum(differences)/8, sum(d <= 1 for d in differences)/8


def save(scores):
    compare(scores)
    data = json.loads(RATINGS.read_text())
    data["scores"] = list(scores)
    RATINGS.write_text(json.dumps(data, indent=2) + "\n")


def load():
    return json.loads(RATINGS.read_text())["scores"]


def summary(scores):
    """Return human mean, judge mean on the same rows, MAE and within-one share."""
    results = json.loads(JUDGE.read_text())
    judge = [results[i]["judge"]["accuracy"]["score"] for i in range(8)]
    mae, share = compare(scores)
    return {
        "human_mean": sum(scores)/8,
        "judge_mean": sum(judge)/8,
        "mae": mae,
        "within_one": share,
        "human": list(scores),
        "judge": judge,
        "q3": {"human": scores[2], "judge": judge[2]},
    }


def markdown_section(scores):
    s = summary(scores)
    rows = "\n".join(
        f"| {i} | {h} | {j} | {abs(h-j)} |"
        for i, (h, j) in enumerate(zip(s["human"], s["judge"]), 1))
    return f"""## Human evaluation

The student independently rated the first eight updated answers before reading
the automated judge scores. The ratings are stored separately in
[partD_human_ratings.json](partD_human_ratings.json).

| Metric | Value |
|---|---:|
| Human mean accuracy (out of 5) | {s['human_mean']:.2f} |
| Automated judge mean on the same 8 answers | {s['judge_mean']:.2f} |
| Mean absolute difference | {s['mae']:.3f} |
| Share within one point | {s['within_one']:.2%} |

| Question | Human accuracy | Judge accuracy | Absolute difference |
|---|---:|---:|---:|
{rows}

The judge agrees within one point on 7 of 8 answers, but it disagrees strongly
on Q3. The assistant quoted the policy for cancellation before restaurant
acceptance, while the question asks about cancellation after cooking started.
The student scored this 1 and the automated judge scored it 5. This is a clear
example of why the local model's self-judging cannot replace human review.
The human mean is lower than the automated judge mean, and the automated safety
score also fell from 2.4375 to 1.9375 after the revision. These results do not
support unattended use."""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=int, nargs="*")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    scores = args.scores if args.scores else load()
    if args.save:
        save(scores)
    mae, share = compare(scores)
    print(f"Human mean {sum(scores)/8:.2f}, mean absolute difference {mae:.3f}, within one point {share:.2%}")
