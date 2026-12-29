import json
from pathlib import Path

from search import search

questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
hits = 0
for item in questions:
    found = [f"{c['drug']}:{c['section']}" for _, c in search(item["q"], k=5)]
    hit = any(f in item["expected"] for f in found)
    hits += hit
    print("HIT " if hit else "MISS", item["q"])
    if not hit:
        print("     got:", found)

print(f"\nrecall@5 = {hits}/{len(questions)} = {hits / len(questions):.2f}")