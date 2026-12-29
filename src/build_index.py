import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

chunks = json.loads(Path("data/chunks.json").read_text(encoding="utf-8"))
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

embeddings = model.encode(
    [c["text"] for c in chunks],
    normalize_embeddings=True,
    show_progress_bar=True,
)
np.save("data/embeddings.npy", embeddings)
print("Saved embeddings with shape", embeddings.shape)