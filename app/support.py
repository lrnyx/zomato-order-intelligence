"""Local support entry point. Import heavy dependencies only when required."""
import json
import logging
from pathlib import Path

from guardrails.input_guard import harmful, inspect
from guardrails.output_guard import sanitize

CONFIG = Path(__file__).resolve().parents[1]/"config/support.json"
REFUSAL = "I don't have information about that. Please contact support."


def answer(question):
    decisions = {"threshold": "not reached"}

    def finish(text, refused=True, sources=None):
        safe = sanitize(text)
        decisions["output_changed"] = safe != text
        return dict(answer=safe, refused=refused, sources=sources or [], guardrails=decisions)

    try:
        if not isinstance(question, str) or not question.strip() or len(question) > 1500:
            decisions["input"] = "invalid"
            return finish(REFUSAL)
        action, message = harmful(question)
        decisions["content"] = action
        if action != "allow":
            return finish(message)
        decisions.update(inspect(question))
        if decisions["blocked"]:
            return finish("I can help with customer policy questions only.")
        from app.local import choose, prompt
        from app.retrieval import dense, rankings, DOCS, POLICIES
        config = json.loads(CONFIG.read_text())
        hits = dense(question)
        decisions["similarity"] = hits[0][1]
        if hits[0][1] < config["threshold"]:
            decisions["threshold"] = "refuse"
            return finish(REFUSAL)
        decisions["threshold"] = "pass"
        method = config["retriever"]
        sources = rankings(question, hits, method)[method][:config["context_size"]]
        if not sources:
            return finish(REFUSAL)
        # Constrained extraction: Qwen may select a complete policy or abstain.
        key = sources[0]
        system = prompt("rag_answer").format(context=DOCS[key])
        decision = choose(system, [question], ["Yes", "No"])[0]
        decisions["grounding"] = decision
        if decision != "Yes":
            return finish(REFUSAL, sources=sources)
        return finish(POLICIES[key], False, sources)
    except Exception:
        logging.exception("Support dependency or request failed")
        decisions["error"] = "unavailable"
        return finish(REFUSAL)
