# src/algorithms/tfidf.py
# TF-IDF keyword extraction (statistical approach, baseline).
#
# DECISION: TF-IDF ko multiple documents chahiye, par user ke paas sirf ek document hai.
# Isliye ek document ko chhote hisson me todte hain aur har hisse ko ek "document" maante hain:
#   - pehle paragraphs (blank line se alag), agar kam se kam 3 mile
#   - warna sentences
# Evaluation me (Phase 4) alag-alag asli documents use honge, ye split sirf app ke liye hai.

import re
import numpy as np
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import run_pipeline


def split_into_documents(text: str, min_docs: int = 3):
    """Text ko 'documents' me todta hai. Return: (list of documents, unit name)."""
    # Blank line (ek ya zyada) se paragraphs alag karo
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) >= min_docs:
        return paragraphs, "paragraphs"

    # Paragraphs kam hain to sentences use karo
    sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
    return sentences, "sentences"


def extract_tfidf(text: str, top_k: int = 10) -> dict:
    """
    Input: raw text, top_k.
    Output dict:
      keywords -> [(term, score), ...] top_k, score ke hisaab se descending
      unit     -> "paragraphs" ya "sentences"
      n_docs   -> kitne documents bane
      terms    -> vocabulary (matrix ke columns ke naam)
      matrix   -> TF-IDF matrix (rows = documents, columns = terms)
    """
    docs, unit = split_into_documents(text)

    # Har document ko preprocessing pipeline se guzaro, final tokens (lemmas) lo
    doc_tokens = [run_pipeline(d)["lemma_tokens"] for d in docs]
    doc_tokens = [t for t in doc_tokens if t]  # khali documents hatao

    if not doc_tokens:
        return {"keywords": [], "unit": unit, "n_docs": 0, "terms": [], "matrix": None}

    # analyzer=lambda: tokens pehle se ban chuke hain, isliye vectorizer ko dobara tokenize
    # karne se rok rahe hain, wo seedha hamari token list use karega.
    # (Callable analyzer scikit-learn ke naye versions me bhi chalta hai.)
    vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens)
    matrix = vectorizer.fit_transform(doc_tokens)  # shape: (n_docs, n_terms)
    terms = vectorizer.get_feature_names_out()

    # Ek word ka final score = saare documents me uske TF-IDF scores ka sum
    scores = np.asarray(matrix.sum(axis=0)).ravel()

    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)[:top_k]
    keywords = [(term, float(score)) for term, score in ranked]

    return {
        "keywords": keywords,
        "unit": unit,
        "n_docs": len(doc_tokens),
        "terms": terms,
        "matrix": matrix,
    }