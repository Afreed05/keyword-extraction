# scripts/inspect_results.py
# results/details.json se pehle 3 documents ke gold keyphrases aur predictions side by side dikhata hai.
# Chalane ke liye (project root se): python scripts\inspect_results.py

import json

# run_evaluation.py ne ye file banayi thi
with open("results/details.json", "r", encoding="utf-8") as f:
    details = json.load(f)

for name in ["TF-IDF (unigram)", "TF-IDF (1-2 gram)"]:
    print("=" * 70)
    print(name)
    for d in details[name][:3]:          # sirf pehle 3 documents
        print("\nDoc id:", d["id"])
        print("GOLD:", d["gold"])         # asli keyphrases (sirf present wale)
        print("PRED:", d["predicted"])    # algorithm ke top-10 phrases
        print("F1@10:", round(d["F1@10"], 3))