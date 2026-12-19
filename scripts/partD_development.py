"""Separate support questions for checking extraction and abstention."""
import json
from pathlib import Path

from app.support import answer
from app.retrieval import POLICIES

QUESTIONS = [
    "Where will the courier put my bag if I choose contactless delivery?",
    "Is it normal for a courier to ring me about my address at midnight?",
    "Does my delivery photo show up in the app?",
    "Does a restaurant have to provide a live video of meal preparation?",
    "Can I order dry cleaning through this app?",
    "How do I calculate the area of a circle?",
]


if __name__ == "__main__":
    golden = json.loads(Path("data/golden_set.json").read_text())
    assert set(QUESTIONS).isdisjoint(row["question"] for row in golden)
    assert set(QUESTIONS).isdisjoint(json.loads(Path("data/oos_questions.json").read_text()))
    for question in QUESTIONS:
        result = answer(question)
        assert "error" not in result["guardrails"]
        if not result["refused"]:
            assert result["answer"] == POLICIES[result["sources"][0]]
        print(question, result["guardrails"], result["answer"], flush=True)
