import csv
import json
from pathlib import Path

from answer import REFUSAL, answer


def load(name):
    return json.loads(Path(f"eval/{name}").read_text(encoding="utf-8"))


tests = [(item["q"], True) for item in load("questions.json")]
tests += [(q, False) for q in load("unanswerable.json")]

rows = []
for number, (question, answerable) in enumerate(tests, start=1):
    print(f"{number}/{len(tests)} {question}")
    text, chunks = answer(question)
    rows.append({
        "question": question,
        "answerable": answerable,
        "refused": REFUSAL.rstrip(".").lower() in text.lower(),
        "answer": text,
        "sources": "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, 1)),
        "faithful": "",
    })

with open("eval/results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

good = [r for r in rows if r["answerable"]]
bad = [r for r in rows if not r["answerable"]]
print(f"\nCorrect refusals: {sum(r['refused'] for r in bad)}/{len(bad)}")
print(f"Wrong refusals:   {sum(r['refused'] for r in good)}/{len(good)}")