# scripts/check_pred_counts.py
# Har algorithm ne har document ke liye average kitne predictions diye, wo dikhata hai.
# Chalane ke liye (project root se): python scripts\check_pred_counts.py

import json

with open("results/details.json", "r", encoding="utf-8") as f:
    details = json.load(f)

for name, docs in details.items():
    counts = [len(d["predicted"]) for d in docs]        # har document ke predictions ki ginti
    short = sum(1 for c in counts if c < 10)             # kitne documents me 10 se kam mile
    avg = sum(counts) / len(counts)
    print(f"{name}: avg predictions = {avg:.2f}, 10 se kam wale docs = {short} / {len(counts)}")