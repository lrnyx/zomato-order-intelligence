"""Reconcile saved evaluations against the original committed Part D run."""
import json
from pathlib import Path
import subprocess

import pandas as pd


def previous(name):
    return subprocess.check_output(["git", "show", "d8ed8f3:reports/"+name], text=True)


def stage(row):
    guard = row["guardrails"]
    if guard.get("blocked"):
        return "Security refusal"
    if guard["threshold"] == "refuse":
        return "Threshold refusal"
    if row["refused"]:
        assert guard["grounding"] in ("unverified", "No")
        return "Grounding refusal"
    return "Reference quote" if row["reference"] == row["answer"] else "Different policy"


def measures(rows):
    result = {label:sum(stage(r)==label for r in rows) for label in
              ["Security refusal","Threshold refusal","Grounding refusal","Reference quote","Different policy"]}
    result["Total refusals"] = sum(r["refused"] for r in rows)
    result["Refused with reference in context"] = sum(
        r["refused"] and r["reference"] in " ".join(r["context"]) for r in rows)
    for field in rows[0]["judge"]:
        result["Mean "+field] = sum(r["judge"][field]["score"] for r in rows)/len(rows)
    return result


if __name__ == "__main__":
    old = json.loads(previous("partD_judge.json"))
    new = json.loads(Path("reports/partD_judge.json").read_text())
    assert len(old) == len(new) == 16
    for before, after in zip(old,new):
        for field in ["question","reference","context","sources"]:
            assert before[field] == after[field]
        for field in ["content","keyword","classifier","threshold","blocked"]:
            assert before["guardrails"][field] == after["guardrails"][field]
        if not after["refused"]:
            assert after["guardrails"]["grounding"] == "Yes"
            assert after["context"][0].endswith(after["answer"])
    comparison = pd.DataFrame({"Original":measures(old),"Updated":measures(new)})
    print(comparison)
    failed = [r["guardrails"] for r in old if stage(r) == "Grounding refusal"]
    measured = [g["quote_similarity"] for g in failed if "quote_similarity" in g]
    details = pd.DataFrame([[i,stage(a),stage(b)] for i,(a,b) in enumerate(zip(old,new),1)],
                           columns=["Golden row","Original","Updated"])
    from scripts.partD_human import load as load_ratings, summary as human_summary
    try:
        human = human_summary(load_ratings())
        human_text = (
            f"Independent student review of the first eight updated answers gives "
            f"human mean accuracy {human['human_mean']:.2f}/5 versus {human['judge_mean']:.2f}/5 "
            f"from the automated judge on the same rows (mean absolute difference {human['mae']:.3f}, "
            f"{human['within_one']:.2%} within one point). On Q3 the assistant quoted the "
            f"pre-acceptance cancellation policy instead of the post-cooking policy; the student "
            f"scored 1 while the judge scored 5. Both sets of scores are preserved.")
    except (FileNotFoundError, KeyError, ValueError):
        human_text = "Human evaluation remains pending."
    Path("reports/partD_comparison.md").write_text(f"""# Part D refusal investigation

The [original run](https://github.com/lrnyx/zomato-order-intelligence/tree/d8ed8f3/reports)
and [updated run](partD_support_assistant.md) cover the same {len(old)} questions.
The standalone cosine sweep evaluates every question. In the original live flow
{sum(r['guardrails']['threshold']=='pass' for r in old)} reached and passed the cutoff.
Security blocked the spoiled-food complaint first. The remaining refusals came
after generation when Qwen did not reproduce a complete policy and the paraphrase
test failed. Of {len(failed)} grounding refusals, {len(measured)} had recorded
cosines below 0.80 ({', '.join(f'{v:.4f}' for v in measured)}). The other
{len(failed)-len(measured)} did not reach that comparison. Prior logs cannot distinguish
empty text, detected abstention and new numerical claims for those cases.

## Single change

Qwen now selects an exact quote or abstention using constrained greedy decoding.
No generated paraphrase enters the response. The top policy, threshold and security
decisions were compared row by row and were unchanged. This removes the need
for a paraphrase check. Qwen can still select an irrelevant policy. An exact
reference quotation measures text agreement only. {human_text}

{comparison.to_markdown(floatfmt='.4f')}

{details.to_markdown(index=False)}

The separate development questions in scripts/partD_development.py were checked
for disjointness from the golden and out-of-scope sets. The original golden set
has already informed development. These comparisons are descriptive.
""")
