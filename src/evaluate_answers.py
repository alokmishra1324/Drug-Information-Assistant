import csv
import json
from datetime import datetime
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

def write_results(rows):
    output_path = Path("eval/results.csv")
    try:
        with output_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError as exc:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fallback_path = output_path.with_name(
            f"{output_path.stem}_{timestamp}{output_path.suffix}"
        )
        with fallback_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"\nCould not overwrite {output_path} ({exc}). "
            f"Saved results to {fallback_path} instead."
        )
    else:
        print(f"\nSaved results to {output_path}")


write_results(rows)

good = [r for r in rows if r["answerable"]]
bad = [r for r in rows if not r["answerable"]]
print(f"Correct refusals: {sum(r['refused'] for r in bad)}/{len(bad)}")
print(f"Wrong refusals:   {sum(r['refused'] for r in good)}/{len(good)}")