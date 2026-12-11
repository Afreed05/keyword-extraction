# scripts/setup_nltk.py
# Ye script NLTK ka zaroori data download karti hai aur phir test karti hai ki sab chal raha hai.
# Internet chahiye. Ek hi baar chalani hai.

import nltk

# ---- Download list ----
# punkt / punkt_tab  -> sentence aur word tokenization ke liye
#                       (NLTK ke naye versions punkt_tab maangte hain, purane punkt, isliye dono)
# stopwords          -> "the, is, and" jaise words hatane ke liye
# wordnet, omw-1.4   -> lemmatization ke liye
# tagger             -> POS tagging (TextRank me baad me kaam aayega)
#                       (version ke hisaab se naam alag hai, jo na mile uska bas message aayega, error nahi)
packages = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
]

print("NLTK version:", nltk.__version__)

for pkg in packages:
    ok = nltk.download(pkg, quiet=True)
    print(f"{pkg}: {'OK' if ok else 'FAILED / not available'}")

# ---- Test: dekhte hain asli kaam chal raha hai ya nahi ----
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

sample = "Keyword extraction is running smoothly. This is a test sentence."

print("\nSentences:", sent_tokenize(sample))
print("Words:", word_tokenize(sample))
print("Stopwords count (english):", len(stopwords.words("english")))
print("Lemma of 'running' (verb):", WordNetLemmatizer().lemmatize("running", "v"))
print("\nSETUP TEST PASSED")