"""Evaluate independent ticket prompts on the same sample."""
import json
import re

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.local import ROOT, LABELS, generate, prompt, parse_category


def triage():
    tickets = pd.read_csv(ROOT/"data/tickets.csv")
    sample = tickets.sample(100, random_state=42)
    examples = re.findall(r"^Ticket: (.*)$", prompt("triage_few_shot"), re.M)
    assert len(set(examples)) == 6 and set(examples).isdisjoint(sample.text)
    assert set(tickets[tickets.text.isin(examples)].category) == set(LABELS)
    sections = []
    scores = []
    for name in ("triage_zero_shot", "triage_few_shot"):
        texts = ["Ticket: "+t for t in sample.text]
        raw = []
        for i in range(0, len(texts), 10):
            raw.extend(generate(prompt(name), texts[i:i+10], 24))
        pred = [parse_category(r) for r in raw]
        assert len(pred) == len(sample) == 100
        labels = LABELS + ["invalid"]
        matrix = confusion_matrix(sample.category, pred, labels=labels)
        precision, recall, _, _ = precision_recall_fscore_support(
            sample.category, pred, labels=LABELS, zero_division=0)
        metrics = pd.DataFrame(dict(precision=precision, recall=recall,
                                    invalid=matrix[:-1,-1]), index=LABELS)
        acc = (sample.category == pred).mean()
        invalid = pred.count("invalid")/len(pred)
        scores.append((acc, invalid))
        print(name, acc, invalid, flush=True)
        sections.append(f"### {name}\n\nAccuracy {acc:.1%}, invalid rate {invalid:.1%}.\n\n"
                        + metrics.to_markdown(floatfmt=".3f") + "\n\n"
                        + pd.DataFrame(matrix[:-1,:-1], index=LABELS, columns=LABELS).to_markdown())
    return ("## Ticket triage\n\n100 tickets per prompt, same seed 42 sample. Six distinct examples "
            "passed text exclusion. Matrices show true rows and predicted columns. Invalid outputs "
            "count as errors and appear separately by true class.\n\n" + "\n\n".join(sections)
            + f"\n\nAdding one example per label changed accuracy by {(scores[1][0]-scores[0][0])*100:+.1f} "
            f"percentage points and invalid rate by {(scores[1][1]-scores[0][1])*100:+.1f} points. "
            "This comparison measures one fixed example set and sample.")


if __name__ == "__main__":
    print(triage())
