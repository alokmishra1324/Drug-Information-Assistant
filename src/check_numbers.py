import csv
import re

with open("eval/results.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        numbers = set(re.findall(r"(\d+(?:\.\d+)?)%", row["answer"]))
        missing = sorted(n for n in numbers
                         if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\.?\d)", row["sources"]))
        if missing:
            print(row["question"], "->", missing)