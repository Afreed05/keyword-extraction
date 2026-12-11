# src/visuals.py
# Saare charts yaha banenge. Har function ek matplotlib figure return karta hai,
# jisse app me st.pyplot(fig) se dikhate hain.

from collections import Counter
import matplotlib.pyplot as plt


def plot_top_words(tokens, top_n, title, color="steelblue"):
    """Top-N sabse zyada aane wale words ka horizontal bar chart."""
    counts = Counter(tokens).most_common(top_n)
    fig, ax = plt.subplots(figsize=(6, 4))

    if counts:
        words = [w for w, _ in counts]
        freqs = [f for _, f in counts]
        ax.barh(words, freqs, color=color)
        ax.invert_yaxis()  # sabse zyada frequency wala upar aaye
        ax.set_xlabel("Frequency")
    else:
        ax.text(0.5, 0.5, "Koi token nahi bacha", ha="center", va="center")
        ax.axis("off")

    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_stage_counts(stages: dict):
    """
    Har stage me total aur unique tokens ka grouped bar chart.
    stages = {"Raw": [tokens], "Cleaned": [tokens], ...}
    """
    names = list(stages.keys())
    totals = [len(stages[n]) for n in names]
    uniques = [len(set(stages[n])) for n in names]

    x = range(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 4))
    bars1 = ax.bar([i - width / 2 for i in x], totals, width, label="Total tokens", color="steelblue")
    bars2 = ax.bar([i + width / 2 for i in x], uniques, width, label="Unique tokens", color="orange")
    ax.bar_label(bars1)  # bar ke upar number likhna
    ax.bar_label(bars2)

    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Count")
    ax.set_title("Tokens at each stage")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_keyword_scores(keywords, title, color="darkorange"):
    """Keywords aur unke scores ka horizontal bar chart. keywords = [(term, score), ...]"""
    fig, ax = plt.subplots(figsize=(6, 4))

    if keywords:
        terms = [k for k, _ in keywords]
        scores = [s for _, s in keywords]
        ax.barh(terms, scores, color=color)
        ax.invert_yaxis()  # sabse zyada score upar
        ax.set_xlabel("Score")
    else:
        ax.text(0.5, 0.5, "Koi keyword nahi mila", ha="center", va="center")
        ax.axis("off")

    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_tfidf_heatmap(matrix, terms, keywords, unit):
    """
    Heatmap: rows = top keywords, columns = documents.
    Dikhata hai ki har keyword kis document me kitna strong hai.
    """
    index = {t: i for i, t in enumerate(terms)}
    top_terms = [k for k, _ in keywords]
    cols = [index[t] for t in top_terms]

    data = matrix[:, cols].toarray()  # shape: (n_docs, n_top_terms)
    n_docs = data.shape[0]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(top_terms) + 1.5)))
    im = ax.imshow(data.T, cmap="YlOrRd", aspect="auto")

    ax.set_yticks(range(len(top_terms)))
    ax.set_yticklabels(top_terms)

    # Bahut zyada documents hon (sentences) to x labels hata do, warna bheed ho jaati hai
    if n_docs <= 30:
        ax.set_xticks(range(n_docs))
        ax.set_xticklabels([f"Doc {i + 1}" for i in range(n_docs)])
    else:
        ax.set_xticks([])

    ax.set_xlabel(f"Documents ({unit})")
    ax.set_title("TF-IDF heatmap: keyword x document")
    fig.colorbar(im, ax=ax, label="TF-IDF")
    fig.tight_layout()
    return fig



def plot_word_graph(G, word_scores, top_nodes=25):
    """
    TextRank ka word graph. Sirf top_nodes sabse zyada score wale words dikhte hain.
    Node ka size aur color = uska PageRank score (bada/gehra = zyada important).
    """
    import networkx as nx  # yaha import: sirf is function ko chahiye

    fig, ax = plt.subplots(figsize=(9, 6))

    if not word_scores:
        ax.text(0.5, 0.5, "Graph khali hai", ha="center", va="center")
        ax.axis("off")
        return fig

    # Top words ka subgraph
    top = sorted(word_scores, key=word_scores.get, reverse=True)[:top_nodes]
    H = G.subgraph(top)
    nodes = list(H.nodes())  # same order sab jagah use hoga

    pos = nx.spring_layout(H, seed=42, k=0.6)  # seed fix: har baar same layout
    scores = [word_scores[n] for n in nodes]
    max_s = max(scores)
    sizes = [300 + 2500 * s / max_s for s in scores]  # score ke hisaab se node size

    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.4)
    nx.draw_networkx_nodes(H, pos, nodelist=nodes, ax=ax, node_size=sizes,
                           node_color=scores, cmap="YlOrRd")
    nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)

    ax.set_title(f"TextRank word graph (top {len(nodes)} words)")
    ax.axis("off")
    fig.tight_layout()
    return fig



def plot_overlap_heatmap(df):
    """Algorithms ke beech common words ki ginti ka heatmap. df = compare.overlap_matrix() ka result."""
    names = list(df.columns)
    values = df.values

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(values, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)

    # Har cell me number likho (gehre cell me safed, halke me kala)
    max_v = values.max() if values.size else 1
    for i in range(len(names)):
        for j in range(len(names)):
            color = "white" if values[i][j] > max_v / 2 else "black"
            ax.text(j, i, int(values[i][j]), ha="center", va="center", color=color)

    ax.set_title("Shared words between algorithms")
    fig.tight_layout()
    return fig


def plot_wordcloud(freqs: dict):
    """Word cloud. freqs = {keyword: score}. Bada word = zyada score."""
    from wordcloud import WordCloud  # yaha import: sirf is function ko chahiye

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if freqs:
        wc = WordCloud(width=900, height=450, background_color="white", colormap="viridis")
        wc.generate_from_frequencies(freqs)
        ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout()
    return fig