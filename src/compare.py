# src/compare.py
# Teeno algorithms (TF-IDF, RAKE, TextRank) ke results compare karne aur combine karne ke functions.
# Input har jagah: algos = {"TF-IDF": [(phrase, score), ...], "RAKE": [...], "TextRank": [...]}

import re
import pandas as pd
from src.evaluation import normalize_phrase  # lowercase + stemming ke liye (same jo evaluation me hai)


def side_by_side(algos: dict, top_k: int) -> pd.DataFrame:
    """Rank ke hisaab se teeno algorithms ke top keywords ek table me (rows = rank, columns = algorithm)."""
    cols = {}
    for name, kws in algos.items():
        phrases = [p for p, _ in kws][:top_k]
        phrases += [""] * (top_k - len(phrases))  # kam mile to khali jagah bhar do
        cols[name] = phrases
    df = pd.DataFrame(cols)
    df.index = range(1, top_k + 1)
    df.index.name = "Rank"
    return df


def word_sets(algos: dict) -> dict:
    """
    Har algorithm ke keywords ko alag-alag words me todke stem karta hai.
    Return: {algo: {stem: dikhane wala original word}}
    Word-level isliye: TF-IDF single words deta hai, RAKE/TextRank phrases, phrase-level match bahut kam milega.
    """
    out = {}
    for name, kws in algos.items():
        stems = {}
        for phrase, _ in kws:
            for w in re.findall(r"[a-z0-9]+", phrase.lower()):
                stem = normalize_phrase(w)  # ek word ka stem
                if stem and stem not in stems:
                    stems[stem] = w  # pehla original word yaad rakho (display ke liye)
        out[name] = stems
    return out


def overlap_matrix(sets: dict) -> pd.DataFrame:
    """Algorithms ke beech kitne words common hain (diagonal = us algorithm ke kul unique words)."""
    names = list(sets.keys())
    data = [[len(set(sets[a]) & set(sets[b])) for b in names] for a in names]
    return pd.DataFrame(data, index=names, columns=names)


def common_words(sets: dict) -> list:
    """Wo words jo saare algorithms ke keywords me aaye."""
    names = list(sets.keys())
    if not names:
        return []
    common = set(sets[names[0]])
    for n in names[1:]:
        common &= set(sets[n])
    return sorted(sets[names[0]][s] for s in common)


def combined_keywords(algos: dict, top_k: int) -> list:
    """
    Combined ranking (DESIGN DECISION: ye app ka feature hai, evaluation me naapa nahi gaya).
    Har algorithm ka score uske max se bhaag diya (0-1), phir same keyword (normalize ke baad) ke scores jod diye.
    Jis keyword ko zyada algorithms ne chuna, uska score zyada.
    Phrase-level match hai: "finite element" aur "finite element model" alag keywords maane jaate hain.
    Return: [{"Keyword", "Combined score", "Found by"}, ...] best pehle.
    """
    combined = {}
    for name, kws in algos.items():
        if not kws:
            continue
        max_s = max(s for _, s in kws) or 1.0  # 0 se bhaagne se bachne ke liye
        for phrase, score in kws:
            key = normalize_phrase(phrase)
            if not key:
                continue
            if key not in combined:
                combined[key] = {"Keyword": phrase, "Combined score": 0.0, "Found by": []}
            combined[key]["Combined score"] += score / max_s
            if name not in combined[key]["Found by"]:
                combined[key]["Found by"].append(name)

    rows = sorted(combined.values(), key=lambda r: r["Combined score"], reverse=True)[:top_k]
    for r in rows:
        r["Found by"] = ", ".join(r["Found by"])
    return rows