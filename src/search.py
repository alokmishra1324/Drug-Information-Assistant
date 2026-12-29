import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
embeddings = np.load("data/embeddings.npy")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# This model expects the instruction on questions, not on documents
PREFIX = "Represent this sentence for searching relevant passages: "


def search(question, k=5):
    query = model.encode(PREFIX + question, normalize_embeddings=True)
    scores = embeddings @ query  # cosine similarity, as vectors are normalized
    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), chunks[i]) for i in top]


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        for score, chunk in search(question):
            body = chunk["text"].split("\n", 1)[1]
            print(f"\n{score:.3f}  {chunk['id']}\n{body[:200]}...")