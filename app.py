# app.py
# Main Streamlit app. Chalane ke liye: streamlit run app.py
import nltk
for pkg in ["punkt","punkt_tab","stopwords","wordnet","omw-1.4","averaged_perceptron_tagger","averaged_perceptron_tagger_eng","vader_lexicon"]:
    nltk.download(pkg, quiet=True)

import re
import streamlit as st
from src.loader import load_document
from src.preprocessing import run_pipeline
from src.visuals import plot_top_words, plot_stage_counts, plot_keyword_scores, plot_tfidf_heatmap
from src.algorithms.tfidf import extract_tfidf
from src.algorithms.rake import extract_rake
from src.algorithms.textrank import extract_textrank
from src.visuals import plot_word_graph, plot_overlap_heatmap, plot_wordcloud
from src.compare import side_by_side, word_sets, overlap_matrix, common_words, combined_keywords
import pandas as pd

# ---- Page ki basic setting ----
st.set_page_config(page_title="Keyword Extraction App", layout="wide")
st.title("Important Keyword Extraction from a Document")

# ---- Sidebar: input lene ka section ----
st.sidebar.header("Input")
uploaded = st.sidebar.file_uploader("Upload file (.txt ya .pdf)", type=["txt", "pdf"])
pasted = st.sidebar.text_area("Ya text yaha paste karo", height=200)

# ---- Document load karo ----
text, source = load_document(uploaded, pasted)

# Agar kuch nahi mila to message dikha ke app yahin rok do
if not text.strip():
    st.info("Left sidebar se document upload karo ya text paste karo.")
    st.stop()

# ---- Raw document ka basic summary ----
st.subheader("Document loaded")
st.write(f"**Source:** {source}")

words = re.findall(r"\b\w+\b", text.lower())  # simple word list, sirf count ke liye

c1, c2, c3 = st.columns(3)
c1.metric("Characters", len(text))
c2.metric("Words", len(words))
c3.metric("Unique words", len(set(words)))

# Poora text ek expander me, taaki page lamba na ho
with st.expander("Raw text dekho"):
    st.text(text)

# =====================================================
# Step 2: Cleaning, stopwords, stage-wise counts
# =====================================================
result = run_pipeline(text)  # saare stages ka result

# Sidebar slider: charts me kitne top words dikhane hain
top_n = st.sidebar.slider("Top N words (charts)", 5, 30, 15)

st.divider()
st.subheader("Step 2: Cleaning and Stopword Removal")

stages = {
    "Raw": result["raw_tokens"],
    "Cleaned": result["cleaned_tokens"],
    "No stopwords": result["no_stop_tokens"],
    "Lemmatized": result["lemma_tokens"],
}
st.pyplot(plot_stage_counts(stages))  # har stage ke baad count kaise ghata

# Before vs after: left me raw words, right me cleaning + stopwords ke baad
col_a, col_b = st.columns(2)
with col_a:
    st.pyplot(plot_top_words(result["raw_tokens"], top_n, "BEFORE: raw top words", "tomato"))
with col_b:
    st.pyplot(plot_top_words(result["no_stop_tokens"], top_n, "AFTER: cleaned, no stopwords", "seagreen"))

with st.expander("Cleaned text dekho"):
    st.text(result["clean_text"])

# =====================================================
# Step 3: Tokenization and Lemmatization
# =====================================================
st.divider()
st.subheader("Step 3: Lemmatization")

# Sirf wahi words dikhao jinka lemma alag hai (jaise running -> run)
changed = sorted({(w, l) for w, l in result["lemma_pairs"] if w != l})
if changed:
    st.write("Words jo lemmatization me badle:")
    st.dataframe(pd.DataFrame(changed, columns=["Original word", "Lemma"]), use_container_width=True)
else:
    st.write("Is text me kisi word ka lemma alag nahi bana.")

st.pyplot(plot_top_words(result["lemma_tokens"], top_n, "Top lemmas (final tokens)", "purple"))

with st.expander("Final tokens ki list"):
    st.write(result["lemma_tokens"])


# =====================================================
# Step 4: TF-IDF keywords (baseline algorithm)
# =====================================================
# Sidebar slider: kitne keywords chahiye
top_k = st.sidebar.slider("Top-K keywords", 3, 20, 10)

st.divider()
st.subheader("Step 4: TF-IDF Keywords (baseline)")

tfidf_out = extract_tfidf(text, top_k=top_k)

if not tfidf_out["keywords"]:
    st.warning("TF-IDF ke liye kaafi text nahi mila.")
else:
    st.caption(f"Text ko {tfidf_out['n_docs']} {tfidf_out['unit']} me toda gaya (har ek ek 'document' maana gaya).")

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_keyword_scores(tfidf_out["keywords"], "TF-IDF top keywords"))
    with col2:
        st.dataframe(
            pd.DataFrame(tfidf_out["keywords"], columns=["Keyword", "TF-IDF score"]),
            use_container_width=True,
        )

    st.pyplot(plot_tfidf_heatmap(
        tfidf_out["matrix"], tfidf_out["terms"], tfidf_out["keywords"], tfidf_out["unit"]
    ))


# =====================================================
# Step 5: RAKE keywords (rule-based)
# =====================================================
st.divider()
st.subheader("Step 5: RAKE Keywords (rule-based)")

rake_kw = extract_rake(text, top_k=top_k)

if not rake_kw:
    st.warning("RAKE ko koi phrase nahi mila.")
else:
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_keyword_scores(rake_kw, "RAKE top keywords", "teal"))
    with col2:
        st.dataframe(pd.DataFrame(rake_kw, columns=["Keyword", "RAKE score"]), use_container_width=True)

# =====================================================
# Step 6: TextRank keywords (graph-based)
# =====================================================
st.divider()
st.subheader("Step 6: TextRank Keywords (graph-based)")

tr_kw, tr_graph, tr_word_scores = extract_textrank(text, top_k=top_k, return_graph=True)

if not tr_kw:
    st.warning("TextRank ke liye kaafi text nahi mila.")
else:
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_keyword_scores(tr_kw, "TextRank top keywords", "crimson"))
    with col2:
        st.dataframe(pd.DataFrame(tr_kw, columns=["Keyword", "TextRank score"]), use_container_width=True)

    # Graph me kitne top words dikhane hain
    graph_nodes = st.slider("Graph me words", 10, 40, 25)
    st.pyplot(plot_word_graph(tr_graph, tr_word_scores, graph_nodes))
    st.caption(f"Graph me kul {tr_graph.number_of_nodes()} words (nodes) aur {tr_graph.number_of_edges()} edges hain.")



# =====================================================
# Step 7: Comparison of algorithms
# =====================================================
st.divider()
st.subheader("Step 7: Comparison of Algorithms")

# Teeno algorithms ke results ek dict me (upar ke steps me ban chuke hain)
algos = {"TF-IDF": tfidf_out["keywords"], "RAKE": rake_kw, "TextRank": tr_kw}

st.write("Top keywords rank ke hisaab se, side by side:")
st.dataframe(side_by_side(algos, top_k), use_container_width=True)

sets = word_sets(algos)  # har algorithm ke keywords ke stemmed words
col1, col2 = st.columns(2)
with col1:
    st.pyplot(plot_overlap_heatmap(overlap_matrix(sets)))
with col2:
    st.write("Teeno algorithms me common words:")
    common = common_words(sets)
    st.write(common if common else "Koi word teeno me common nahi.")

# =====================================================
# Step 8: Final keywords (combined) + word cloud + download
# =====================================================
st.divider()
st.subheader("Step 8: Final Keywords (combined)")
st.caption("Har algorithm ka score uske max se bhaag ke (0-1) jod diya gaya. Jis keyword ko zyada algorithms ne chuna, wo upar.")

final_rows = combined_keywords(algos, top_k)

if not final_rows:
    st.warning("Final keywords banane ke liye kaafi results nahi mile.")
else:
    final_df = pd.DataFrame(final_rows)

    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(plot_keyword_scores(
            [(r["Keyword"], r["Combined score"]) for r in final_rows],
            "Final top keywords (combined)", "royalblue",
        ))
    with col2:
        st.dataframe(final_df, use_container_width=True)

    # Word cloud ke liye top 40 keywords (zyada words se cloud bhara hua dikhta hai)
    cloud_freqs = {r["Keyword"]: r["Combined score"] for r in combined_keywords(algos, 40)}
    st.pyplot(plot_wordcloud(cloud_freqs))

    # CSV download button
    st.download_button(
        "Download keywords (CSV)",
        final_df.to_csv(index=False).encode("utf-8"),
        file_name="keywords.csv",
        mime="text/csv",
    )