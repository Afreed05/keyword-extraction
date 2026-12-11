# src/algorithms/rake.py
# RAKE (rule-based): text ko stopwords aur punctuation par todke candidate phrases banata hai,
# phir word co-occurrence se score deta hai. Library: rake-nltk.
# NOTE: rake-nltk ke alag versions me thoda API fark ho sakta hai. Agar yaha error aaye to
# error paste karna, ya rake-nltk ke docs/README se Rake() ke parameters check karna.

import re
from rake_nltk import Rake


def extract_rake(text: str, top_k: int = 10, max_length: int = 4):
    """
    Ek document se RAKE keywords.
    max_length: phrase me max kitne words (bahut lambe phrases ko rokne ke liye).
    Return: [(phrase, score), ...] best pehle, top_k tak.
    """
    # Hyphen ko space bana diya: RAKE default tokenizer hyphen par phrase tod deta hai
    # ("high-fidelity" -> "high" aur "fidelity" alag phrases). Space se ek hi phrase bana rehta hai.
    text = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " ", text)

    # min_length=1 -> single word phrases bhi allowed
    rake = Rake(min_length=1, max_length=max_length)
    rake.extract_keywords_from_text(text)

    # (score, phrase) ki list, score ke hisaab se descending
    ranked = rake.get_ranked_phrases_with_scores()

    return [(phrase, float(score)) for score, phrase in ranked[:top_k]]


def extract_rake_corpus(texts: list, top_k: int = 10, max_length: int = 4):
    """Documents ki list par RAKE chalata hai. Har document ka alag result (RAKE ko corpus nahi chahiye)."""
    return [extract_rake(t, top_k=top_k, max_length=max_length) for t in texts]