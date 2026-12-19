"""Compare eight student accuracy ratings, in review table order."""
import argparse
import json
from pathlib import Path


def compare(scores):
    if len(scores) != 8 or any(type(s) is not int or not 1 <= s <= 5 for s in scores):
        raise ValueError("Supply eight integer scores from 1 through 5")
    results = json.loads(Path("reports/partD_judge.json").read_text())
    differences = [abs(s-results[i]["judge"]["accuracy"]["score"]) for i,s in enumerate(scores)]
    return sum(differences)/8, sum(d <= 1 for d in differences)/8


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=int, nargs=8)
    args = parser.parse_args()
    mae, share = compare(args.scores)
    print(f"Mean absolute difference {mae:.3f}, within one point {share:.2%}")
