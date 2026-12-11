# src/preprocessing.py
# Text cleaning pipeline: raw -> cleaning -> stopwords hatana -> lemmatization.
# run_pipeline() har stage ka result dict me return karta hai, taaki app har stage visualize kar sake.

import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# Stopwords ka set (set me search tez hoti hai)
STOP_WORDS = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()

def _wordnet_pos(tag: str) -> str:
    """NLTK POS tag ko WordNet ke tag me badalta hai (lemmatizer ko yehi chahiye)."""
    if tag.startswith("J"):
        return "a"  # adjective
    if tag.startswith("V"):
        return "v"  # verb
    if tag.startswith("R"):
        return "r"  # adverb
    return "n"      # baaki sab noun maan lo


def clean_text(text: str) -> str:
    """Lowercase, URLs hatana, numbers aur symbols hatana (sirf letters bachte hain)."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # URLs hatao
    text = re.sub(r"[^a-z\s]", " ", text)          # letters aur space ke alawa sab hatao
    text = re.sub(r"\s+", " ", text).strip()       # extra spaces hatao
    return text


def run_pipeline(text: str) -> dict:
    """
    Input: raw text.
    Output: dict jisme har stage ke tokens hain:
      raw_tokens      -> bina kuch hataye saare words (Phase 1 jaisa count)
      cleaned_tokens  -> cleaning + tokenization ke baad (chhote words len<=2 bhi hate)
      no_stop_tokens  -> stopwords hatane ke baad
      lemma_tokens    -> lemmatization ke baad (final tokens)
      lemma_pairs     -> (original word, lemma) ki list, before/after table ke liye
    """
    # Stage 1: raw tokens
    raw_tokens = re.findall(r"\b\w+\b", text.lower())

    # Stage 2: cleaning + tokenization
    cleaned = clean_text(text)
    tokens = [t for t in word_tokenize(cleaned) if len(t) > 2]

    # POS tagging stopwords hatane se PEHLE karte hain, kyunki poore sentence context me tag sahi aata hai
    tagged = pos_tag(tokens)

    # Stage 3: stopwords hatana
    kept = [(w, tag) for w, tag in tagged if w not in STOP_WORDS]
    no_stop_tokens = [w for w, _ in kept]

    # Stage 4: lemmatization (POS ke saath, taaki "running" -> "run" sahi ho)
    lemma_pairs = []
    for w, tag in kept:
        lemma = _lemmatizer.lemmatize(w, _wordnet_pos(tag))
        # lemma agar stopword ya bahut chhota ban jaye to chhod do
        if lemma not in STOP_WORDS and len(lemma) > 2:
            lemma_pairs.append((w, lemma))
    lemma_tokens = [lemma for _, lemma in lemma_pairs]

    return {
        "clean_text": cleaned,
        "raw_tokens": raw_tokens,
        "cleaned_tokens": tokens,
        "no_stop_tokens": no_stop_tokens,
        "lemma_tokens": lemma_tokens,
        "lemma_pairs": lemma_pairs,
    }