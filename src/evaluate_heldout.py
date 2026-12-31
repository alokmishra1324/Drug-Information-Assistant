import csv

from answer import answer

QUESTIONS = [  # (question, answerable)
    ("Can I drink alcohol while taking metformin?", True),
    ("Who should not take lisinopril?", True),
    ("What should I do if I miss a dose of omeprazole?", True),
    ("Can levothyroxine be used to lose weight?", True),
    ("Is amoxicillin used for ear infections?", True),
    ("Can I drink grapefruit juice with Lipitor?", True),
    ("Is it safe to stop Zoloft suddenly?", True),
    ("What is the dose of insulin?", False),
    ("Can clopidogrel cause bleeding?", False),
    ("How should I store warfarin tablets?", False),
]

with open("eval/heldout_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["question", "answerable", "refused", "answer", "sources", "faithful"])
    for question, answerable in QUESTIONS:
        text, hits = answer(question)
        refused = "can't answer that" in text
        sources = "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(hits, 1))
        writer.writerow([question, answerable, refused, text, sources, ""])
        print(f"{'OK ' if refused != answerable else 'BAD'} {question}")