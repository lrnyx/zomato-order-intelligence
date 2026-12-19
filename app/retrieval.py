"""Persistent cosine retrieval and lexical and neural ranking."""
import json
import re
from functools import lru_cache

import chromadb
import numpy as np
import torch
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from app.local import MODELS, ROOT

POLICIES = {d["doc_id"]: d["text"] for d in json.loads((ROOT/"data/help_center.json").read_text())}
DOCS = {key: f"{key}: {text}" for key, text in POLICIES.items()}
METHODS = ["dense", "bm25", "hybrid", "reranked"]
ENCODER = "all-MiniLM-L6-v2"
CROSS = "ms-marco-MiniLM-L-6-v2"


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokens(d) for d in DOCS.values()])


@lru_cache(maxsize=2)
def load(name):
    path = MODELS/name
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if name == CROSS:
        # Avoid fused kernels and low precision on Apple Silicon.
        from safetensors.torch import load_file
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_config(config, attn_implementation="eager")
        state = load_file(str(path/"model.safetensors"))
        state.pop("bert.embeddings.position_ids", None)
        model.load_state_dict(state, strict=True)
        model.double()
    else:
        model = AutoModel.from_pretrained(path, local_files_only=True)
    return tokenizer, model.eval()


@torch.inference_mode()
def encode(texts):
    tokenizer, model = load(ENCODER)
    batch = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    mask = batch.attention_mask.unsqueeze(-1)
    vectors = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
    vectors = torch.nn.functional.normalize(vectors).numpy()
    assert vectors.shape == (len(texts), 384)
    assert np.max(abs(np.linalg.norm(vectors, axis=1)-1)) <= 1e-6
    return vectors


@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path=str(ROOT/".chroma"),
                                     settings=Settings(anonymized_telemetry=False))


@lru_cache(maxsize=1)
def collection():
    store = client().get_collection("policies", embedding_function=None)
    if store.count() != len(DOCS) or store.configuration["hnsw"]["space"] != "cosine":
        raise ValueError("Rebuild policy index")
    return store


def dense(query, category=None):
    results = collection().query(query_embeddings=encode([query]).tolist(), n_results=10,
                                 where={"category": category} if category else None)
    return list(zip(results["ids"][0], [1-d for d in results["distances"][0]]))


def fusion(*lists):
    scores = {}
    for ranking in lists:
        for rank, key in enumerate(ranking[:10], 1):
            scores[key] = scores.get(key, 0) + 1/(60+rank)
    return sorted(scores, key=lambda k: (-scores[k], k))[:10]


@torch.inference_mode()
def rankings(query, hits, method="reranked"):
    result = {"dense": [key for key, score in hits]}
    if method == "dense":
        return result
    scores = dict(zip(DOCS, bm25.get_scores(tokens(query))))
    result["bm25"] = sorted((k for k in scores if scores[k] > 0),
                            key=lambda k: (-scores[k], k))[:10]
    result["hybrid"] = fusion(result["dense"], result["bm25"])
    if method == "reranked":
        ids = result["hybrid"]
        tokenizer, model = load(CROSS)
        batch = tokenizer([query]*len(ids), [DOCS[k] for k in ids],
                          padding=True, truncation=True, return_tensors="pt")
        logits = dict(zip(ids, model(**batch).logits.flatten().tolist()))
        if not np.isfinite(list(logits.values())).all() or np.ptp(list(logits.values())) == 0:
            raise ArithmeticError("Invalid cross-encoder scores")
        result["reranked"] = sorted(ids, key=lambda k: (-logits[k], k))
    return result
