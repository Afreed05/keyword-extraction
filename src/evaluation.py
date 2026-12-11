# src/evaluation.py
# Evaluation ke saare functions: dataset load, phrase normalization, P/R/F1@k, aur poore dataset ka average.
# Is file me koi algorithm nahi hai, sirf naapne ka kaam hai.

import json
import re
from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()


def normalize_phrase(phrase: str) -> str:
    """
    Phrase ko comparison ke liye normalize karta hai:
    lowercase -> sirf letters/numbers ke words (hyphen, symbols hat jaate hain) -> har word ka stem.
    Isse "Neural Networks" aur "neural network", ya "high-fidelity" aur "high fidelity" match ho jaate hain.
    """
    words = re.findall(r"[a-z0-9]+", phrase.lower())
    return " ".join(_stemmer.stem(w) for w in words)


def load_inspec(path: str, gold_mode: str = "present") -> list:
    """
    Inspec ki .jsonl file padhta hai.
    Return: list of dict {"id", "text", "gold"}
      text -> title + abstract (jis par algorithm chalega)
      gold -> reference keyphrases
    gold_mode:
      "present" -> sirf prmu tag 'P' wale (jo text me exactly hain), TF-IDF/RAKE/TextRank sirf yahi nikaal sakte hain
      "all"     -> saare keyphrases (absent wale bhi, score kam aayega)
    """
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)  # har line ek document

            text = rec["title"].strip() + ". " + rec["abstract"].strip()

            if gold_mode == "present":
                # keyphrases aur prmu ki list barabar order me hain, isliye zip se jodte hain
                gold = [kp for kp, tag in zip(rec["keyphrases"], rec["prmu"]) if tag == "P"]
            else:
                gold = list(rec["keyphrases"])

            docs.append({"id": rec["id"], "text": text, "gold": gold})
    return docs


def precision_recall_f1_at_k(predicted: list, gold: list, k: int):
    """
    Ek document ke liye P, R, F1 @k.
    Steps: predicted ko normalize karo -> duplicates hatao (order bacha ke) -> top k lo -> gold se match karo.
    Precision = hits / (top-k me kitne predictions the), Recall = hits / (gold ke unique phrases).
    Return: (precision, recall, f1)
    """
    # 1. predicted: normalize + duplicates hatao + top k tak ruko
    top, seen = [], set()
    for phrase in predicted:
        norm = normalize_phrase(phrase)
        if norm and norm not in seen:
            seen.add(norm)
            top.append(norm)
        if len(top) == k:
            break

    # 2. gold ka normalized set
    gold_set = {normalize_phrase(g) for g in gold if normalize_phrase(g)}

    # Predictions ya gold khali ho to sab zero
    if not top or not gold_set:
        return 0.0, 0.0, 0.0

    # 3. kitne predictions gold me mile
    hits = sum(1 for p in top if p in gold_set)
    precision = hits / len(top)
    recall = hits / len(gold_set)
    f1 = 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def evaluate(predictions: list, docs: list, ks=(5, 10)):
    """
    Poore dataset ka average (macro average: har document barabar weight).
    predictions[i] -> docs[i] ke liye predicted phrases ki list (score ke hisaab se sorted, best pehle).
    Jin documents me gold khali hai unhe skip karte hain.
    Return: (scores dict, details list)
      scores  -> {"P@5":..., "R@5":..., "F1@5":..., "P@10":..., ..., "n_docs": N}
      details -> har document ka id, gold, predicted, F1 (error analysis ke liye)
    """
    sums = {f"{m}@{k}": 0.0 for k in ks for m in ("P", "R", "F1")}
    details = []
    n_docs = 0

    for doc, pred in zip(docs, predictions):
        if not doc["gold"]:
            continue  # gold nahi hai to naap nahi sakte
        n_docs += 1
        detail = {"id": doc["id"], "gold": doc["gold"], "predicted": pred[: max(ks)]}
        for k in ks:
            p, r, f1 = precision_recall_f1_at_k(pred, doc["gold"], k)
            sums[f"P@{k}"] += p
            sums[f"R@{k}"] += r
            sums[f"F1@{k}"] += f1
            detail[f"F1@{k}"] = f1
        details.append(detail)

    # Sum ko document count se bhaag do = average
    scores = {name: (total / n_docs if n_docs else 0.0) for name, total in sums.items()}
    scores["n_docs"] = n_docs
    return scores, details