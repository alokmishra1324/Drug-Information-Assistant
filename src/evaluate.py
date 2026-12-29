import json
from pathlib import Path

from search import search

questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))

for mode in ["dense", "bm25", "hybrid", "rerank"]:
    hits, reciprocal = 0, 0.0
    print(f"\n=== {mode} ===")
    for item in questions:
        found = [f"{c['drug']}:{c['section']}" for _, c in search(item["q"], 5, mode)]
        ranks = [r for r, f in enumerate(found, start=1) if f in item["expected"]]
        if ranks:
            hits += 1
            reciprocal += 1 / ranks[0]
        else:
            print("MISS", item["q"])
    n = len(questions)
    print(f"recall@5 = {hits / n:.2f} | MRR = {reciprocal / n:.2f}")