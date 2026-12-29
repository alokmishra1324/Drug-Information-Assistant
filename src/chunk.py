import json
import re
from pathlib import Path

MAX_WORDS = 220
OVERLAP_SENTENCES = 1


def split_subsections(text):
    """Split at subsection headings such as '2.3 Initial and Maintenance Dosing'."""
    match = re.match(r"\s*(\d{1,2}) ", text)
    if not match:
        return [text]
    number = match.group(1)
    # The lookbehinds skip cross-references such as "( 2.3 )"
    heading = rf"(?<![(,] )(?<![(\d.]){number}\.\d{{1,2}} (?=[A-Z])"
    cuts = [0] + [m.start() for m in re.finditer(heading, text)] + [len(text)]
    return [text[a:b].strip() for a, b in zip(cuts, cuts[1:])]


def split_long(text):
    """Pack whole sentences into chunks of at most MAX_WORDS words."""
    sentences = []
    for sentence in re.split(r"(?<=[.!?]) +(?=[A-Z])", text):
        words = sentence.split()
        # Flattened tables can form one huge "sentence", so cut those by words
        for i in range(0, len(words), MAX_WORDS):
            sentences.append(" ".join(words[i:i + MAX_WORDS]))

    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > MAX_WORDS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:]
            if len(" ".join(current + [sentence]).split()) > MAX_WORDS:
                current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


records = json.loads(Path("data/labels.json").read_text(encoding="utf-8"))
chunks = []
for record in records:
    for section, text in record["sections"].items():
        count = 0
        for part in split_subsections(text):
            if len(part.split()) < 5:  # a heading with nothing under it
                continue
            for piece in split_long(part):
                count += 1
                title = section.replace("_", " ")
                chunks.append({
                    "id": f"{record['drug']}-{section}-{count}",
                    "drug": record["drug"],
                    "section": section,
                    "text": f"Drug: {record['drug']}. Section: {title}.\n{piece}",
                })

Path("data/chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
sizes = [len(c["text"].split()) for c in chunks]
print(f"{len(chunks)} chunks | average {sum(sizes) // len(sizes)} words | largest {max(sizes)}")