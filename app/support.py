"""Local support entry point. Import heavy dependencies only when required."""
import json
import logging
import re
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
        from app.local import generate, prompt
        from app.retrieval import encode, dense, rankings, DOCS, POLICIES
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
        context = "\n".join(DOCS[k] for k in sources)
        raw = generate(prompt("rag_answer").format(context=context), [question], 90)[0].strip()
        # Permit only verbatim policy evidence. Discard additions from the generator.
        for key in sources:
            if POLICIES[key] in raw:
                decisions["grounding"] = "quoted"
                return finish(POLICIES[key], False, sources)
        # Never publish an unverified paraphrase. Only display the original policy.
        policy = POLICIES[sources[0]]
        numbers = set(re.findall(r"[0-9]+", raw))
        abstained = re.search(r"do not know|don.t know|not (in|provided|available|specified)|cannot answer|unsure", raw, re.I)
        if raw and not abstained and numbers <= set(re.findall(r"[0-9]+", policy)):
            reply, evidence = encode([raw, policy])
            similarity = float(reply @ evidence)
            decisions["quote_similarity"] = similarity
            if similarity >= 0.80:
                decisions["grounding"] = "verified paraphrase, displaying original"
                return finish(policy, False, sources)
        decisions["grounding"] = "unverified"
        return finish(REFUSAL, sources=sources)
    except Exception:
        logging.exception("Support dependency or request failed")
        decisions["error"] = "unavailable"
        return finish(REFUSAL)
