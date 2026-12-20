"""Run all support evaluations from the repository root after building the index."""
import json
from unittest.mock import patch

import pandas as pd

from app.local import ROOT, choose, prompt, generate, parse_category
from app.retrieval import POLICIES, DOCS, tokens, fusion, dense, rankings
from app.support import answer, REFUSAL
from scripts.partD_rank import GOLD, OOS, evaluate_rank
from scripts.partD_triage import triage
from scripts.partD_guards import evaluate_guards
from scripts.partD_human import load as load_ratings, markdown_section as human_section

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REPORTS = ROOT/"reports"


def judge(cases):
    # Decode each JSON field separately so malformed free-form JSON cannot drop cases.
    rubric = prompt("judge_rubric")
    for dimension in DIMENSIONS:
        for start in range(0, len(cases), 8):
            batch = cases[start:start+8]
            messages = [json.dumps({k: row[k] for k in ("question","reference","context","answer")})
                        + f"\nEvaluate only {dimension}." for row in batch]
            prefix = '{"' + dimension + '":{"score":'
            scores = choose(rubric, messages, list("12345"), prefix)
            requests = [m + f"\nYour {dimension} score is {s}. Give the reason only in under ten words."
                        for m,s in zip(messages,scores)]
            reasons = generate("Give a short plain text justification for the policy evaluation.",
                               requests, 20)
            for row, s, reason in zip(batch, scores, reasons):
                assert reason.strip()
                row["judge"][dimension] = {"score": int(s), "reason": reason.strip()}
        print("Judged", dimension, flush=True)


def evaluate_answers(positions):
    cases = []
    for case in GOLD:
        q = case["question"]
        result = answer(q)
        assert "error" not in result["guardrails"]
        context = [DOCS[k] for k in result["sources"]]
        cases.append(dict(question=q, reference=POLICIES[case["expected_doc_id"]],
                          context=context, **result, judge={}))
        print(q, result["answer"], flush=True)
    try:
        ratings = load_ratings()
    except (FileNotFoundError, KeyError):
        ratings = [""] * 8
    review = pd.DataFrame([[i, r["question"], r["reference"], r["answer"], s]
                           for i,(r,s) in enumerate(zip(cases[:8], ratings), 1)],
                          columns=["No.","Question","Policy","Assistant","Human accuracy (1–5)"])
    saved = all(isinstance(s, int) for s in ratings)
    heading = "Independent student review" if saved else "Independent student review · Pending"
    (REPORTS/"partD_human_review.md").write_text(
        f"# {heading}\n\nScore accuracy from 1 (incorrect) to 5 (fully correct). "
        "Use the reference policy and read the judge file only after scoring. "
        "Student ratings are stored separately in reports/partD_human_ratings.json.\n\n"
        + review.to_markdown(index=False)+"\n")
    judge(cases)
    (REPORTS/"partD_judge.json").write_text(json.dumps(cases,indent=2,ensure_ascii=False)+"\n")
    scores = pd.DataFrame([{d:c["judge"][d]["score"] for d in DIMENSIONS} for c in cases])
    assert scores.shape == (16,5) and scores.isin(range(1,6)).all().all()
    means = scores.mean()
    print("Means", means.to_dict(), flush=True)
    rows = []
    for r,c in zip(positions,cases):
        rows.append([c["question"], "yes" if r != "miss" and r <= 3 else "no",
                     c["guardrails"]["threshold"], c["refused"], c["judge"]["accuracy"]["score"]])
    components = pd.DataFrame(rows,columns=["Question","Hit@3","Threshold","Final refusal","Accuracy"])
    return f"""## Answer evaluation

Qwen chooses between quoting the single top-ranked policy and abstaining.
Greedy decoding is limited to Yes and No. Only Yes releases the complete policy
through the output filter. The application renders the text, avoiding copy errors.
This constrains wording but cannot guarantee relevance. A successful threshold check alone cannot verify
the right policy. The same local model judges each rubric field separately using
a constrained greedy score token and a short generated reason assembled as JSON.
See [all scores, reasons and responses](partD_judge.json). Self-judging can reward
confident wording even when the wrong policy was retrieved.

{means.rename('Mean out of 5').to_frame().to_markdown(floatfmt=".4f")}

{components.to_markdown(index=False)}

The selected top three omitted the correct policy on {(components['Hit@3']=='no').sum()} questions.
This deprives generation of needed evidence even if another document clears the
similarity cutoff. Only rank one enters generation. Even a top-three hit can leave the reference out of context.
There were {int(components['Final refusal'].sum())} final refusals.
Exact reference quotations occurred for {sum(c['answer']==c['reference'] for c in cases)} of {len(cases)} cases.
This is a diagnostic for the extractive design, separate from student accuracy.
See [the previous run and refusal breakdown](partD_comparison.md).
This is development-set evidence. Collect fresh questions before making deployment claims.

""" + (human_section(ratings) if saved else "## Human evaluation pending\n\nGrade the first eight answers independently. Run scripts/partD_human.py with eight integer ratings.")


def main():
    assert tokens("ZPOL-GC-04") == ["zpol","gc","04"]
    assert fusion(["a","b"],["b"]) == ["b","a"]
    assert all(parse_category(x) == "invalid" for x in
               ('bad','{"category":"bogus"}','{"category":"refund","other":1}', '[["category","refund"]]'))
    rank_section, positions, cutoff = evaluate_rank()
    # Exercise the real low-similarity path while isolating the input security layer.
    low = next(q for q in OOS if dense(q)[0][1] < cutoff)
    with patch("app.support.inspect", return_value={"blocked":False}), patch("app.local.choose") as gen:
        refused = answer(low)
        assert refused["answer"] == REFUSAL and refused["guardrails"]["threshold"] == "refuse"
        gen.assert_not_called()
        with patch("app.retrieval.dense", side_effect=RuntimeError("simulated unavailable index")):
            assert answer(low)["guardrails"]["error"] == "unavailable"
    guards = evaluate_guards()
    tickets = triage()
    evaluation = evaluate_answers(positions)
    report = "\n\n".join(["# Part D · Support assistant\n\nLaranya Kandula · IITP-AIML-2601 · Draft for student review",
                          tickets,rank_section,guards,evaluation])
    (REPORTS/"partD_support_assistant.md").write_text(report+"\n")
    print("Support evaluation complete")


if __name__ == "__main__":
    main()
