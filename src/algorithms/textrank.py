# src/algorithms/textrank.py
# TextRank (graph-based): words ka graph banta hai, PageRank se importance nikalti hai.
#
# Pipeline:
#  1. POS tagging -> sirf noun (NN*) aur adjective (JJ*) words candidate maane jaate hain
#  2. Graph: har candidate word ek node; window ke andar aane wale 2 candidate words ke beech edge
#  3. PageRank (networkx) se har word ka score
#  4. Top words jo text me lagatar paas paas aate hain, unhe jodke phrase banate hain
#     (phrase score = uske words ke scores ka sum)

import re
import networkx as nx
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))

# Word valid hai agar letters/digits ka ho (hyphen wale words jaise "high-fidelity" bhi chalenge)
WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _is_candidate(word: str, tag: str) -> bool:
    """Word graph ka node banega ya nahi: noun/adjective ho, stopword na ho, sirf number na ho."""
    if not (tag.startswith("NN") or tag.startswith("JJ")):
        return False
    return bool(WORD_RE.fullmatch(word)) and word not in STOP_WORDS and not word.isdigit() and len(word) >= 2


def _tag_text(text: str):
    """Text ko tokenize + POS tag karta hai. Return: [(lowercase word, is_candidate), ...] text ke order me."""
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)  # POS tagging original case par behtar chalti hai, isliye lowercase baad me
    return [(w.lower(), _is_candidate(w.lower(), tag)) for w, tag in tagged]


def build_word_graph(tagged: list, window: int = 4):
    """
    Graph banata hai. window = kitne tokens ke andar aane wale candidate words jude.
    Window poore text ke token positions par hai (stopword beech me ho to wo bhi position gine jaate hain).
    Edge ka weight = do words kitni baar saath aaye.
    """
    G = nx.Graph()
    for i, (w1, c1) in enumerate(tagged):
        if not c1:
            continue
        G.add_node(w1)
        for j in range(i + 1, min(i + window, len(tagged))):  # aage ke window-1 tokens
            w2, c2 = tagged[j]
            if c2 and w2 != w1:
                if G.has_edge(w1, w2):
                    G[w1][w2]["weight"] += 1
                else:
                    G.add_edge(w1, w2, weight=1)
    return G


def extract_textrank(text: str, top_k: int = 10, window: int = 4, max_len: int = 4, return_graph: bool = False):
    """
    Input: text, top_k (kitne phrases), window, max_len (phrase me max words).
    Output: [(phrase, score), ...] best pehle.
    return_graph=True -> (keywords, G, word_scores) return hoga (app me graph dikhane ke liye).
    """
    tagged = _tag_text(text)
    G = build_word_graph(tagged, window)

    if G.number_of_nodes() == 0:
        return ([], G, {}) if return_graph else []

    # PageRank: alpha=0.85 standard damping factor, weight = edge ka co-occurrence count
    word_scores = nx.pagerank(G, alpha=0.85, weight="weight")

    # Top words select karo: kam se kam 2*top_k, ya total words ka ek tihai (jo bhi zyada ho)
    # (words jodke phrase banne se ginti kam ho jaati hai, isliye zyada words chunte hain)
    n_select = max(2 * top_k, len(word_scores) // 3)
    selected = set(sorted(word_scores, key=word_scores.get, reverse=True)[:n_select])

    # Text me lagatar aane wale selected words ko jodke phrases banao
    phrase_scores = {}
    run = []  # abhi tak ka lagatar selected words ka run

    def flush():
        """Run ko phrase bana ke save karo (agar kuch hai)."""
        if run:
            phrase = " ".join(run)
            score = sum(word_scores[w] for w in run)
            # Same phrase kai baar aaye to best score rakho
            phrase_scores[phrase] = max(score, phrase_scores.get(phrase, 0.0))

    for word, is_cand in tagged:
        if is_cand and word in selected:
            run.append(word)
            if len(run) == max_len:  # bahut lamba phrase na bane
                flush()
                run = []
        else:
            flush()  # selected word nahi mila: run khatam
            run = []
    flush()  # text ke end ka run

    ranked = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    if return_graph:
        return ranked, G, word_scores
    return ranked


def extract_textrank_corpus(texts: list, top_k: int = 10, window: int = 4, max_len: int = 4):
    """Documents ki list par TextRank (har document ka alag graph)."""
    return [extract_textrank(t, top_k=top_k, window=window, max_len=max_len) for t in texts]