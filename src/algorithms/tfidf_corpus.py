# src/algorithms/tfidf_corpus.py
# EVALUATION ke liye TF-IDF: poora dataset (500 abstracts) ek corpus hai, har abstract ek document.
# IDF isi corpus se banta hai, isliye scores sahi aate hain.
# (App ke single-document wale TF-IDF me paragraphs ko documents maana tha, wo src/algorithms/tfidf.py me hai.)

import re
import numpy as np
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

STOP_WORDS = set(stopwords.words("english"))

# Token = ek word (hyphen wale words ek hi token, jaise "high-fidelity") ya koi ek punctuation character
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[^\sa-z0-9]")


def _is_candidate_word(tok: str) -> bool:
    """Word tabhi candidate me jaayega jab: letter/digit se shuru ho, stopword na ho,
    sirf number na ho, aur kam se kam 2 characters ka ho."""
    return tok[0].isalnum() and tok not in STOP_WORDS and not tok.isdigit() and len(tok) >= 2


def make_analyzer(max_n: int):
    """
    Ek analyzer function banata hai jo text se candidate phrases (1 se max_n words) nikaalta hai.
    Phrase kabhi stopword ya punctuation ke upar se nahi guzarta (jaise "kidney of trauma" nahi banega).
    """
    def analyzer(text: str):
        phrases = []
        run = []  # lagatar aaye candidate words
        # last me "." jod diya taaki aakhri run bhi process ho jaaye
        for tok in TOKEN_RE.findall(text.lower()) + ["."]:
            if _is_candidate_word(tok):
                run.append(tok)
            else:
                # Run khatam hua (stopword ya punctuation mila): isme se saare n-grams nikaalo
                for n in range(1, max_n + 1):
                    for i in range(len(run) - n + 1):
                        phrases.append(" ".join(run[i:i + n]))
                run = []
        return phrases
    return analyzer


def extract_tfidf_corpus(texts: list, top_k: int = 10, max_n: int = 2):
    """
    Input: texts (documents ki list), top_k, max_n (phrase me max kitne words).
    Output: har document ke liye [(phrase, score), ...] top_k, best pehle.
    """
    # analyzer=hamara function -> vectorizer apna tokenization chhod ke seedha hamare phrases leta hai
    vectorizer = TfidfVectorizer(analyzer=make_analyzer(max_n))
    matrix = vectorizer.fit_transform(texts).tocsr()  # rows = documents, columns = phrases
    terms = vectorizer.get_feature_names_out()

    results = []
    for i in range(matrix.shape[0]):
        row = matrix.getrow(i)           # ek document ki row
        idx, vals = row.indices, row.data  # sirf non-zero phrases aur unke scores
        order = np.argsort(-vals)[:top_k]  # score ke hisaab se descending, top_k tak
        results.append([(terms[idx[j]], float(vals[j])) for j in order])
    return results