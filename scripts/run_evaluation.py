# scripts/run_evaluation.py
# Inspec test split par algorithms chalata hai aur results table banata hai.
# Chalane ke liye (project root se): python scripts\run_evaluation.py

import os
import sys
import json

# scripts/ folder se chalane par "src" import nahi hota, isliye project root path me jod diya
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from src.evaluation import load_inspec, evaluate
from src.algorithms.tfidf_corpus import extract_tfidf_corpus
from src.algorithms.rake import extract_rake_corpus
from src.algorithms.textrank import extract_textrank_corpus

DATA_PATH = os.path.join("data", "raw", "inspec_test.jsonl")
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---- Dataset load: gold = sirf "present" keyphrases ----
docs = load_inspec(DATA_PATH, gold_mode="present")
texts = [d["text"] for d in docs]
print("Documents loaded:", len(docs))
print("Avg gold keyphrases per doc:", round(sum(len(d["gold"]) for d in docs) / len(docs), 2))

# ---- Jo systems evaluate karne hain: naam -> function (texts leke ranked [(phrase, score)] return kare) ----
# Naye algorithms (RAKE, TextRank) baad me isi dict me jodenge.
systems = {
    "TF-IDF (unigram)": lambda t: extract_tfidf_corpus(t, top_k=10, max_n=1),
    "TF-IDF (1-2 gram)": lambda t: extract_tfidf_corpus(t, top_k=10, max_n=2),
    "RAKE": lambda t: extract_rake_corpus(t, top_k=10, max_length=4),
    "TextRank": lambda t: extract_textrank_corpus(t, top_k=10, window=4, max_len=4),
}

rows = []
all_details = {}

for name, run in systems.items():
    print(f"\nRunning: {name} ...")
    ranked = run(texts)
    # Sirf phrases chahiye (score nahi), best pehle
    predictions = [[phrase for phrase, _ in doc_ranked] for doc_ranked in ranked]

    scores, details = evaluate(predictions, docs, ks=(5, 10))
    print("Evaluated docs:", scores["n_docs"])

    row = {"Algorithm": name}
    row.update({k: round(v, 4) for k, v in scores.items() if k != "n_docs"})
    rows.append(row)
    all_details[name] = details

# ---- Results table ----
table = pd.DataFrame(rows)
print("\n=== RESULTS (Inspec test, present keyphrases) ===")
print(table.to_string(index=False))

table.to_csv(os.path.join(RESULTS_DIR, "results.csv"), index=False)
with open(os.path.join(RESULTS_DIR, "details.json"), "w", encoding="utf-8") as f:
    json.dump(all_details, f, ensure_ascii=False, indent=1)  # error analysis ke liye

print("\nSaved: results\\results.csv aur results\\details.json")