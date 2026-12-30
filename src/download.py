import json
import time
from pathlib import Path

import requests

URL = "https://api.fda.gov/drug/label.json"

DRUGS = [
    "warfarin", "metformin", "atorvastatin", "lisinopril", "amoxicillin",
    "omeprazole", "levothyroxine", "sertraline", "amlodipine", "ibuprofen",
]

SECTIONS = [
    "boxed_warning", "indications_and_usage", "dosage_and_administration",
    "contraindications", "warnings_and_cautions", "warnings",
    "adverse_reactions", "drug_interactions",
    "use_in_specific_populations", "overdosage",
]


def is_single_drug(label, drug):
    """Skip combination products such as 'amlodipine and atorvastatin'."""
    names = label.get("openfda", {}).get("generic_name", [])
    if len(names) != 1:
        return False
    name = names[0].lower()
    return name.startswith(drug) and " and " not in name and "," not in name


def fetch_label(drug):
    search = (f'openfda.generic_name:"{drug}" AND '
              'openfda.product_type:"HUMAN PRESCRIPTION DRUG"')
    response = requests.get(URL, params={"search": search, "limit": 20}, timeout=30)
    response.raise_for_status()
    matches = [r for r in response.json()["results"] if is_single_drug(r, drug)]
    if not matches:
        return None
    # Several companies sell the same drug; take the most complete label
    return max(matches, key=lambda r: sum(s in r for s in SECTIONS))


def main():
    records = []
    for drug in DRUGS:
        try:
            label = fetch_label(drug)
        except requests.exceptions.RequestException as exc:
            raise SystemExit(
                f"Unable to reach the openFDA API while fetching {drug}. "
                "Check your internet connection, DNS, proxy, or VPN, then try again. "
                f"Details: {exc}"
            ) from None

        if label is None:
            print(f"{drug}: no match")
            continue
        sections = {s: "\n".join(label[s]) for s in SECTIONS if s in label}
        records.append({"drug": drug, "set_id": label["set_id"], "sections": sections,
                    "tables": label.get("adverse_reactions_table", [])})
        print(f"{drug}: {len(sections)} sections, {sum(map(len, sections.values()))} characters")
        time.sleep(0.5)  # be polite to the free API

    Path("data").mkdir(exist_ok=True)
    Path("data/labels.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nSaved {len(records)} labels to data/labels.json")


if __name__ == "__main__":
    main()