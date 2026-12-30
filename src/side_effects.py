import re


def read_rows(chunk_text):
    """Turn one table chunk into [(effect, drug_percent, placebo_percent)]."""
    body = chunk_text.split("\n", 2)[-1].strip().rstrip(".")
    rows = []
    for row in re.split(r"(?<=%)\.\s+", body):
        name, _, values = row.partition(": ")
        columns = {}
        for item in values.split(", "):
            label, _, value = item.rpartition(" ")
            columns[label.lower()] = value
        placebo = [v for k, v in columns.items() if "placebo" in k]
        others = [k for k in columns if "placebo" not in k]
        key = "any dose" if "any dose" in columns else others[0] if len(others) == 1 else None
        if key is None or len(placebo) != 1:
            return []  # layout we don't understand
        rows.append((name, columns[key], placebo[0]))
    return rows


def side_effect_list(chunks):
    """Sorted list built from table chunks, or None if it can't be done safely."""
    found = {}
    drugs = set()
    for n, chunk in enumerate(chunks, start=1):
        if "-table-" not in chunk["id"]:
            continue
        drugs.add(chunk["drug"])
        rows = read_rows(chunk["text"])
        if not rows:
            return None
        for name, drug_value, placebo_value in rows:
            if name in found and found[name][:2] != (drug_value, placebo_value):
                return None  # same effect with different numbers in two tables
            found[name] = (drug_value, placebo_value, n)
        # Drop an unlabelled row that repeats a "men only" or "women only" row
    for name in list(found):
        for suffix in (" (men only)", " (women only)"):
            labelled = found.get(name + suffix)
            if labelled and name in found and labelled[:2] == found[name][:2]:
                del found[name]
    if not found or len(drugs) != 1:
        return None

    def percent(item):
        number = re.search(r"\d+(\.\d+)?", item[1][0])
        return float(number.group()) if number else 0.0

    return "\n".join(
        f"- {name}: {drug_value} (placebo {placebo_value}) [{n}]"
        for name, (drug_value, placebo_value, n) in sorted(found.items(), key=percent, reverse=True)
    )