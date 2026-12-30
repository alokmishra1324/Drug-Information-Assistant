import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

MAX_WORDS = 220
OVERLAP_SENTENCES = 1

ROWS_PER_CHUNK = 7
NUMBER_RUN = r"(?:\b\d+(?:\.\d+)?\s+){3,}\d+(?:\.\d+)?"  # 4 or more numbers in a row


def table_rows(html):
    """Turn each row of a side-effect table into a sentence with column names."""
    header, group, sentences = None, "", []
    for tr in BeautifulSoup(html, "html.parser").find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if header is None:
            if len(cells) > 2 and any("placebo" in c.lower() for c in cells):
                header = cells
            continue
        if len(cells) == len(header) and any(re.search(r"\d", c) for c in cells[1:]):
            # A row holding only patient counts is a heading such as "Men only"
            if all(re.fullmatch(r"\(?\s*[Nn]\s*=\s*[\d,]+\s*\)?|", c) for c in cells[1:]):
                group = cells[0]
                continue
            effect = re.sub(r"\s*\(\d\)$", "", cells[0])  # drop footnote markers
            if group:
                effect = f"{effect} ({group.lower()})"
            values = []
            for name, value in zip(header[1:], cells[1:]):
                unit = "%" if "%" in name and value[-1:].isdigit() else ""
                name = re.sub(r"%|\(\s*\)|\(?[Nn]\s*=\s*[\d,]+\)?", "", name).strip()
                values.append(f"{name} {value}{unit}")
            sentences.append(f"{effect}: {', '.join(values)}.")
    return sentences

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
    rows = [r for html in record.get("tables", []) for r in table_rows(html)]
    print(f"{record['drug']}: {len(rows)} table rows")
    for i in range(0, len(rows), ROWS_PER_CHUNK):
        chunks.append({
            "id": f"{record['drug']}-adverse_reactions-table-{i // ROWS_PER_CHUNK + 1}",
            "drug": record["drug"],
            "section": "adverse_reactions",
            "text": f"Drug: {record['drug']}. Section: adverse reactions.\n"
                    "Side effects, percent of patients in each group:\n"
                    + " ".join(rows[i:i + ROWS_PER_CHUNK]),
        })

    for section, text in record["sections"].items():
        if section == "adverse_reactions" and rows:
            text = re.sub(NUMBER_RUN, "", text)  # remove the garbled numbers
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