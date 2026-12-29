import requests

URL = "https://api.fda.gov/drug/label.json"
params = {"search": 'openfda.generic_name:"warfarin"', "limit": 1}

response = requests.get(URL, params=params, timeout=30)
response.raise_for_status()

label = response.json()["results"][0]

print("Brand name:", label["openfda"].get("brand_name"))
print("\nFields in this label:")
for key, value in label.items():
    print(f"- {key}: {len(str(value))} characters")