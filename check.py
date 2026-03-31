from pathlib import Path
p = Path(r"C:\Users\HP\Desktop\c programs\nlp\cleaned_pretty.json")
print("exists", p.exists(), "size", p.stat().st_size if p.exists() else "N/A")
import json
with p.open("r", encoding="utf-8") as f:
    data = json.load(f)
print("top type:", type(data))
# if dict, show keys and lengths
if isinstance(data, dict):
    for k,v in data.items():
        print(k, type(v), len(v) if isinstance(v, list) else "")
# if list, print first item
if isinstance(data, list):
    print("first item keys:", list(data[0].keys())[:20])
