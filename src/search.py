import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
embeddings = np.load("data/embeddings.npy")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

PREFIX = "Represent this sentence for searching relevant passages: "


def search(question, k=5, mode="dense"):
    if mode == "rerank":
        candidates = [c for _, c in search(question, 20, "dense")]
        scores = reranker.predict([(question, c["text"]) for c in candidates])
        order = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), candidates[i]) for i in order]
    query = model.encode(PREFIX + question, normalize_embeddings=True)
    dense = embeddings @ query
    keyword = bm25.get_scores(tokenize(question))

    if mode == "dense":
        scores = dense
    elif mode == "bm25":
        scores = keyword
    else:  # hybrid: reciprocal rank fusion
        scores = np.zeros(len(chunks))
        for ranking in (dense, keyword):
            for rank, i in enumerate(np.argsort(ranking)[::-1], start=1):
                scores[i] += 1 / (60 + rank)

    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), chunks[i]) for i in top]


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        for score, chunk in search(question):
            body = chunk["text"].split("\n", 1)[1]
            print(f"\n{score:.3f}  {chunk['id']}\n{body[:200]}...")