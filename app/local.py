"""Offline inference. No model downloads occur during requests."""
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / ".local_models"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.set_num_threads(4)
torch.manual_seed(42)


def prompt(name):
    return (ROOT / "prompts" / (name + ".txt")).read_text().strip()


@lru_cache(maxsize=1)
def language_model():
    path = MODELS / "Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    return tokenizer, model


@torch.inference_mode()
def generate(system, messages, limit=32):
    tokenizer, model = language_model()
    chats = [tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": message}],
        tokenize=False, add_generation_prompt=True) for message in messages]
    batch = tokenizer(chats, return_tensors="pt", padding=True)
    output = model.generate(**batch, do_sample=False, max_new_tokens=limit,
                            pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(output[:, batch.input_ids.size(1):], skip_special_tokens=True)


LABELS = "delivery_delay refund wrong_item payment_failure food_quality account".split()


def parse_category(raw):
    try:
        pairs = json.loads(raw, object_pairs_hook=lambda items: items)
        if isinstance(pairs, list) and len(pairs) == 1 and isinstance(pairs[0], tuple) and pairs[0][0] == "category" and pairs[0][1] in LABELS:
            return pairs[0][1]
    except (ValueError, TypeError, IndexError, KeyError):
        pass
    return "invalid"


def classify_ticket(text, prompt):
    return parse_category(generate(prompt, ["Ticket: " + text], 24)[0])


@torch.inference_mode()
def choose(system, messages, choices, prefix=""):
    """Greedy decoding constrained to one of several single-token answers."""
    tokenizer, model = language_model()
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in choices]
    assert all(len(i) == 1 for i in ids)
    chats = [tokenizer.apply_chat_template(
        [{"role":"system","content":system},{"role":"user","content":message}],
        tokenize=False, add_generation_prompt=True) + prefix for message in messages]
    batch = tokenizer(chats, padding=True, return_tensors="pt")
    logits = model(**batch, logits_to_keep=1).logits[:, -1, [i[0] for i in ids]]
    return [choices[i] for i in logits.argmax(dim=1).tolist()]
