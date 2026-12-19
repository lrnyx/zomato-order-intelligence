"""Select the ranking and similarity cutoff on the assessment questions."""
import json
import numpy as np
import pandas as pd

from app.local import ROOT
from app.retrieval import METHODS, dense, rankings, tokens, POLICIES

GOLD = json.loads((ROOT/"data/golden_set.json").read_text())
OOS = json.loads((ROOT/"data/oos_questions.json").read_text())


def evaluate_rank():
    evidence = json.loads((ROOT/".chroma/build.json").read_text())
    assert len(GOLD) == 16 and len(OOS) == 8
    rows, similarities = [], []
    failed = False
    for case in GOLD:
        q, expected = case["question"], case["expected_doc_id"]
        hits = dense(q)
        similarities.append(hits[0][1])
        try:
            results = rankings(q, hits, "hybrid" if failed else "reranked")
        except ArithmeticError:
            failed = True
            results = rankings(q, hits, "hybrid")
        if failed:
            results["reranked"] = results["hybrid"]
        rows.append([q, expected] + [results[m].index(expected)+1 if expected in results[m]
                                     else "miss" for m in METHODS])
    ranks = pd.DataFrame(rows, columns=["Question","Expected"]+METHODS)
    if failed:
        ranks["reranked"] = ranks["hybrid"]
    metrics = {}
    for m in METHODS:
        values = np.array([np.inf if r == "miss" else r for r in ranks[m]])
        metrics[m] = (np.mean(values <= 3), np.mean(1/values))
    best = max(METHODS, key=metrics.get)
    summary = pd.DataFrame.from_dict(metrics, orient="index", columns=["Hit@3","MRR"])
    outside = np.array([dense(q)[0][1] for q in OOS])
    sweep = []
    for t in [0.25,0.30,0.35,0.40,0.45,0.50]:
        passed = sum(s >= t for s in similarities)
        refused = int(sum(outside < t))
        sweep.append([t, passed/16, refused/8, (passed+refused)/24])
    cutoff = max(sweep, key=lambda r: (r[3], -r[0]))[0]
    config = dict(retriever=best, threshold=cutoff, context_size=1, rrf_k=60,
                  candidates=10, cross_encoder_fallback=failed, encoder="all-MiniLM-L6-v2", distance="cosine")
    (ROOT/"config/support.json").write_text(json.dumps(config, indent=2)+"\n")
    print(ranks.to_string(), summary, sweep, config, sep="\n", flush=True)
    failures = []
    for q, key, *positions in rows:
        misses = [m for m,r in zip(METHODS,positions) if r == "miss" or r > 3]
        if "bm25" not in misses:
            continue
        fixes = [m for m in METHODS if m not in misses]
        missing = sorted(set(tokens(POLICIES[key])) - set(tokens(q)))
        detail = ", ".join(w for w in missing if len(w) >= 5)
        fix = "Top-three recovery by " + ", ".join(fixes) if fixes else "Try expanding customer paraphrases with policy synonyms."
        failures.append(f"- **{q}** BM25 missed the top three. Vocabulary mismatch is plausible. "
                        f"Exact policy terms missing from the query include {detail}. {fix}")
    assert len(failures) >= 2
    table = pd.DataFrame(sweep, columns=["Threshold","Golden passed","OOS refused","Combined"])
    section = f"""## Policy index

Chroma count {evidence['count']}. Each entry is doc_id followed by a colon, space and policy text.
Maximum text length {evidence['text_max']} characters, indexed maximum {evidence['indexed_max']}.
Recursive splitting at 300 left each policy intact. Splitting would separate conditions from
benefits and compete for limited context slots. MiniLM attention-mask mean pooling gave
{evidence['dimension']} features. Unit norms passed within 1e-6 for documents and queries.
Cosine similarity equals one minus distance. Category is the two letters after ZPOL-.
For “How do I get a refund?” filtered to RF, results were
{', '.join(f'{k} ({s:.4f})' for k,s in evidence['refund_hits'])}.

## Retrieval

Top ten per method. BM25 uses lowercase letters and digits and positive scores.
Hybrid sums 1/(60 + one-based rank) for present entries only. {"Fallback: MS MARCO produced invalid scores, so the reranked column copies hybrid throughout." if failed else "MS MARCO reranks the hybrid ten with verified finite, nonconstant scores."} A miss contributes zero reciprocal rank.

{ranks.to_markdown(index=False)}

{summary.to_markdown(floatfmt=".6f")}

Choose highest Hit@3, then MRR, then first column in table order. Selected **{best}**.

{chr(10).join(failures[:2])}

## Threshold only

{table.to_markdown(index=False,floatfmt=".5f")}

Choose {cutoff:.2f} by maximizing (golden passed + OOS refused)/24, breaking ties downward.
These are gate decisions before generation. High cutoffs reject legitimate paraphrases,
low cutoffs admit unrelated questions. The first four OOS cases cover scheduling, groceries,
split payments and dietary listings. The remaining four concern music, astronomy, passports
and literature. None of these answers appears in the reviewed policies.
Both selections reuse evaluation data and may overstate future performance."""
    return section, ranks[best].tolist(), cutoff
