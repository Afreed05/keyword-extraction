# scripts/download_data.py
# Inspec dataset ka TEST split (500 abstracts) download karti hai aur uska format dikhati hai.
# Chalane ke liye: python scripts\download_data.py
# Dataset: Inspec (Hulth, 2003), Hugging Face mirror "taln-ls2n/inspec".
# NOTE: dataset ke license ki clear jankari nahi mili, isliye ye file GitHub par commit nahi hogi
# (data/raw/ .gitignore me hai). Sirf ye script repo me jaati hai.

import json
import os
import urllib.request

# ---- Settings ----
URL = "https://huggingface.co/datasets/taln-ls2n/inspec/resolve/main/test.jsonl"
SAVE_DIR = os.path.join("data", "raw")
SAVE_PATH = os.path.join(SAVE_DIR, "inspec_test.jsonl")

# data/raw folder na ho to bana do
os.makedirs(SAVE_DIR, exist_ok=True)

# ---- Download ----
if os.path.exists(SAVE_PATH):
    print("File pehle se hai, download skip:", SAVE_PATH)
else:
    print("Download ho raha hai:", URL)
    try:
        # User-Agent header lagaya hai taaki server request block na kare
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(SAVE_PATH, "wb") as out:
            out.write(resp.read())
        print("Saved:", SAVE_PATH)
    except Exception as e:
        # Download fail hua to manual tareeka batao aur band karo
        print("\nDOWNLOAD FAIL:", e)
        print("Manual tareeka:")
        print("1. Browser me kholo: https://huggingface.co/datasets/taln-ls2n/inspec")
        print("2. 'Files and versions' tab me test.jsonl dhundo aur download karo")
        print("3. Usse is naam se save karo:", SAVE_PATH)
        raise SystemExit(1)

# ---- Format check: file padh ke dikhao ----
docs = []
with open(SAVE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            docs.append(json.loads(line))  # har line ek JSON record hai

print("\nTotal documents:", len(docs))
print("Fields (keys):", list(docs[0].keys()))

first = docs[0]
print("\n--- Pehla document ---")
for key, value in first.items():
    text = str(value)
    print(f"{key}: {text[:200]}")