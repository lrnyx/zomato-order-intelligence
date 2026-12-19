"""Rebuild only the local support collection."""
import json

from app.retrieval import DOCS, POLICIES, ROOT, client, collection, dense, encode


def chunks(text, size=300):
    if len(text) <= size:
        return [text]
    cut = text.rfind(" ", 0, size+1)
    if cut <= 0:
        cut = size
    return [text[:cut]] + chunks(text[cut:].lstrip(), size)


def main():
    assert len(DOCS) == 18 and all(chunks(s) == [s] for s in DOCS.values())
    vectors = encode(list(DOCS.values()))
    db = client()
    if "policies" in [c.name for c in db.list_collections()]:
        db.delete_collection("policies")
    store = db.create_collection("policies", embedding_function=None,
                                 configuration={"hnsw": {"space": "cosine"}})
    store.add(ids=list(DOCS), documents=list(DOCS.values()), embeddings=vectors.tolist(),
              metadatas=[{"category": k[5:7]} for k in DOCS])
    hits = dense("How do I get a refund?", "RF")
    assert {k for k, _ in hits} == {k for k in DOCS if k.startswith("ZPOL-RF")}
    evidence = dict(count=collection().count(), dimension=vectors.shape[1],
                    text_max=max(map(len, POLICIES.values())), indexed_max=max(map(len, DOCS.values())),
                    refund_hits=hits)
    (ROOT/".chroma/build.json").write_text(json.dumps(evidence))
    print(evidence)


if __name__ == "__main__":
    main()
