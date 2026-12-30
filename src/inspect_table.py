import json
from pathlib import Path

import requests

records = json.loads(Path("data/labels.json").read_text(encoding="utf-8"))
set_id = next(r["set_id"] for r in records if r["drug"] == "atorvastatin")

response = requests.get(
    "https://api.fda.gov/drug/label.json",
    params={"search": f'set_id:"{set_id}"', "limit": 1},
    timeout=30,
)
response.raise_for_status()
tables = response.json()["results"][0].get("adverse_reactions_table", [])

print("Number of tables:", len(tables))
Path("data/atorvastatin_tables.html").write_text("\n\n".join(tables), encoding="utf-8")
if tables:
    print(tables[0][:3000])