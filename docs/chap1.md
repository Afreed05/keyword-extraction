Chapter 1: Revision notes
Concept: keyword = wo word/phrase jo text ka topic batata hai. Keyphrase = 2+ words ka keyword.
Kyun chahiye: bahut saare documents padhna insaan ke bas ka nahi, program topic nikaal deta hai.
Kaise kaam karta hai: 1) candidates banao, 2) har candidate ko score do, top k lo.
Formula: is chapter me koi nahi.
Pseudocode: candidates = words minus stopwords → score[word] = count → top k.
Tere project me: preprocessing.py (candidates ke liye text saaf), algorithms/ (score), evaluation.py (gold se compare).
Limitations: sirf gin ke kaam adhoora (kam baar aaya naam miss ho jaata hai), "important" subjective hai, 86% gold phrases multi-word hain.
Self-test: (1) document aur corpus me fark? (2) present keyphrase kise kehte hain? (3) gin ke keywords nikalne me ek problem?
pos_tag(tokens) stopwords hatane se pehle chalta hai, kyunki tagger poore sentence ke context se tag lagata hai. Stopwords pehle hata do to context toot jaata hai.
_wordnet_pos() NLTK ke tag ko lemmatizer ke tag me badalta hai (J→adjective, V→verb, R→adverb, baaki noun).
TextRank me sirf NN* aur JJ* wale words graph ke node bante hain.
Chapter 2: Revision notes
Concept: raw text ko saaf karke aisi form me laana jisme same cheezein same ginni jaayein.
Kyun chahiye: "Football", "football", "FOOTBALL," computer ke liye alag hain, isse counts bikhar jaate hain.
Kaise kaam karta hai: lowercase → punctuation/numbers hatana → tokenize → POS tag → stopwords hatana → lemmatize.
Formula: koi nahi.
Pseudocode: tokens = word_tokenize(clean(text)), tagged = pos_tag(tokens), keep = non-stopwords, lemma = lemmatize(word, pos).
Tere project me: src/preprocessing.py (clean_text, run_pipeline), stemming evaluation.py ke normalize_phrase me, n-grams tfidf_corpus.py ke make_analyzer me.
Limitations: numbers hatane se "3D" jaisa phrase kharab, tagger galti karta hai, stemming ka output meaningless ho sakta hai, n badhane par kachra phrases bhi badhte hain.
Self-test: (1) stemming vs lemmatization? (2) POS tagging stopwords se pehle kyun? (3) unigram ke bajaye bigram kyun behtar raha?
## Chapter 2 ke jawab check

1. **Aadha sahi.** Reason me "case sensitive" theek hai, par wo sirf "Football" vs "football" vs "FOOTBALL" ko explain karta hai. Teesre token me comma bhi chipka tha ("FOOTBALL,"). Computer **exact characters** compare karta hai, isliye capital letters aur comma dono se alag ginta hai.
2. **Ab sahi.** Stemming suffix kaat ke replace karta hai (kabhi meaningless word), lemmatization dictionary se proper form deta hai. Ek baat jod lo: lemmatizer ko POS chahiye.
3. **Sahi**, ek chhoti detail ke saath: output `['Do', "n't", 'stop', '.']` hota hai, "Do" capital D ke saath, kyunki `word_tokenize` lowercase nahi karta.
4. **Sahi.** Default POS noun hota hai, isliye "running" waisa hi reh jaata.
5. **Tune skip kiya, to answer ye hai:**
   - 1-2 gram behtar isliye ki gold phrases me **86% multi-word** hain (3850 me se sirf 525 single-word). Unigram ka F1@10 0.0602 tha, bigram ke saath 0.1367. 2-word gold phrases par unigram ka recall sirf 1.1% tha, 1-2 gram ka 20.3%.
   - `pos_tag` stopwords hatane se pehle isliye chalta hai ki tagger aas-paas ke words dekh ke tag lagata hai. Example: "to book a flight" me "to" dekh ke "book" verb ban jaata hai. Stopwords pehle hata do to context toot jaata hai.

## Chapter 2: Revision notes

- **Concept:** raw text ko saaf karke aisi form me laana jisme same cheezein same ginni jaayein.
- **Kyun chahiye:** "Football", "football", "FOOTBALL," computer ke liye alag hain, isse counts bikhar jaate hain.
- **Kaise kaam karta hai:** lowercase → punctuation/numbers hatana → tokenize → POS tag → stopwords hatana → lemmatize.
- **Formula:** koi nahi.
- **Pseudocode:** `tokens = word_tokenize(clean(text))`, `tagged = pos_tag(tokens)`, `keep = non-stopwords`, `lemma = lemmatize(word, pos)`.
- **Tere project me:** `src/preprocessing.py` (`clean_text`, `run_pipeline`), stemming `evaluation.py` ke `normalize_phrase` me, n-grams `tfidf_corpus.py` ke `make_analyzer` me.
- **Limitations:** numbers hatane se "3D" jaisa phrase kharab, tagger galti karta hai, stemming ka output meaningless ho sakta hai, n badhane par kachra phrases bhi badhte hain.
- **Self-test:** (1) stemming vs lemmatization? (2) POS tagging stopwords se pehle kyun? (3) unigram ke bajaye bigram kyun behtar raha?

---

## Chapter 3: Text ko numbers me badalna

**3.1 Bag of Words (BoW)**

Computer ko numbers chahiye, words nahi. BoW har document ko ek **row of numbers** banata hai: vocabulary ka har word ek column, aur cell me us document me wo word kitni baar aaya.

3 documents (stopword "is" pehle hi hata diya):
- D1: cricket fun
- D2: football fun
- D3: cricket cricket match

Vocabulary: cricket, football, fun, match

| | cricket | football | fun | match |
|---|---|---|---|---|
| D1 | 1 | 0 | 1 | 0 |
| D2 | 0 | 1 | 1 | 0 |
| D3 | 2 | 0 | 0 | 1 |

Isko "bag" kehte hain kyunki **word ka order ignore** hota hai: "dog bites man" aur "man bites dog" ka vector same ban jaata hai. Ye BoW ki limitation hai.

Asli data me vocabulary hazaaron words ki hoti hai aur zyada tar cells 0 hote hain. Isliye is matrix ko **sparse matrix** me rakhte hain, jisme sirf non-zero values store hoti hain (memory bachti hai).

Tere code me: `fit_transform(...)` ek sparse matrix return karta hai (`tfidf.py`, `tfidf_corpus.py`), aur heatmap me `.toarray()` se use dense karte hain. `TfidfVectorizer` andar pehle counts banata hai, phir weights lagata hai.

**3.2 Term Frequency (TF)**

TF(word, document) = wo word us document me kitni baar aaya. Upar ki table me D3 me TF(cricket) = 2.

Variants (formula ke alag roop):
- Raw count: 2
- Relative: count / document ke total words = 2/3 (lambe documents ke liye fair)
- Log scaling: bahut zyada repeat hone par bhi score kam badhta hai

Scikit-learn me default kaunsa hota hai, ye `TfidfVectorizer` ke docs me `sublinear_tf` parameter ke paas verify kar lena. Main andaaza nahi lagaunga.

Limitation: sirf TF se "the" jaise common words upar aate hain, jo Chapter 1 me dekha tha.

**3.3 Document Frequency (DF)**

DF(word) = **kitne documents** me wo word aaya (total count nahi). Upar ki table me cricket 3 baar aaya (D1 me 1, D3 me 2), par DF(cricket) = 2, kyunki sirf D1 aur D3 me hai.

DF(football) = 1, DF(fun) = 2, DF(match) = 1.

Intuition: jo word har document me aata ho (high DF), wo kisi ek document ko special nahi banata. Jo word kam documents me ho (low DF), wo us document ko alag pehchaan deta hai. Yahi baat Chapter 4 me **IDF** ban jaati hai.

Tere project me: evaluation me DF 500 abstracts ke corpus se banta hai. App me ek document ko paragraphs me todke paragraphs ko documents maante hain, to DF paragraphs ke beech banta hai.

---

## Chapter 3: Quiz (sab jawab ek message me)

1. Teen documents: D1 "football is fun", D2 "football football match", D3 "cricket is fun". "is" hata ke alphabetical vocabulary aur BoW matrix likho.
2. Upar ke D2 me TF(football) raw count aur relative (count/total words) dono kya hain?
3. Upar ke teeno documents me DF(football), DF(fun) aur DF(cricket) kya hain?
4. "dog bites man" aur "man bites dog" ka BoW vector same kyun aata hai, aur isse keyword extraction me kya limitation aati hai?
5. Agar ek word har document me aaye to uska DF kya hoga, aur wo keyword ke kaam ka kyun nahi hoga? Aur: sparse matrix kyun use karte hain?

Jawab likho, check karunga. Phir Chapter 3 ke notes aur Chapter 4 (TF-IDF) shuru.
## Chapter 4, Part B

**4.4 TF-IDF ke variants**

TF-IDF ka ek hi formula nahi hota, teen jagah variants hain:

| Hissa | Variants |
|---|---|
| TF | raw count, relative (count / total words), log scaling |
| IDF | classic `ln(N/df)`, smoothed `ln((1+N)/(1+df)) + 1` (scikit-learn ka default) |
| Normalization | L2 (vector ko uski lambai se bhaag do), ya koi nahi |

Isliye viva me hamesha bolo "maine scikit-learn ka variant use kiya". Parameters ke naam (`sublinear_tf`, `smooth_idf`, `norm`) `TfidfVectorizer` ke docs se verify kar lena. Ek aur naam sun lo: **BM25**, jo TF-IDF ka improved cousin hai aur search engines me use hota hai. Abhi sirf naam yaad rakho.

**4.5 Ek hi document ko "documents" me todna**

Problem: IDF ke liye multiple documents chahiye. Agar tere paas sirf **1 document** hai, to N = 1 aur har word ka df = 1. Classic formula me `idf = ln(1/1) = 0`, yaani **saare scores 0**. Scikit-learn ke smoothed version me saare words ka idf barabar (1) aata hai, to ranking sirf TF se hoti hai, yaani wapas sirf gin ke (jo Chapter 1 me kamzor dikha tha).

Solution jo humne app me kiya: document ko **paragraphs** me todo (kam se kam 3 mile to), warna **sentences** me, aur har tukde ko ek "document" maano. Ab N > 1 hai, to IDF ka matlab ban jaata hai.

Tere code me (`src/algorithms/tfidf.py`):

```python
docs, unit = split_into_documents(text)          # paragraphs ya sentences
doc_tokens = [run_pipeline(d)["lemma_tokens"] for d in docs]
matrix = vectorizer.fit_transform(doc_tokens)    # rows = tukde, columns = words
scores = np.asarray(matrix.sum(axis=0)).ravel()  # har word ka final score = sab tukdon ke scores ka sum
```

Limitations (ye viva me khud bata dena):
1. **Topic word ko saza mil sakti hai:** agar main topic ka word har paragraph me aaye, to uska IDF kam ho jaata hai, jabki wahi asli keyword hai. Ye is trick ki sabse badi kamzori hai.
2. Paragraphs ki ginti kam ho (3-4) to IDF noisy hota hai. Sentences ko documents banao to har tukda bahut chhota hota hai.
3. Paragraph ya sentence me todna **hamara design decision** hai, koi standard rule nahi.

Isliye evaluation me ye trick use nahi hui. Wahan 500 alag-alag abstracts (alag-alag topics) ek corpus hain, aur IDF sach me meaningful hai.

**4.6 Tere project me poora flow**

App path: text → `split_into_documents` → har tukde par `run_pipeline` → lemma tokens → `TfidfVectorizer` (analyzer = tokens pehle se bane hain, vectorizer dobara tokenize nahi karta) → matrix → `sum` → top-K. Heatmap isi matrix se banta hai (rows = keywords, columns = paragraphs), jo dikhata hai ki kaun sa keyword kis paragraph me strong hai.

Evaluation path: 500 abstracts → `TfidfVectorizer(analyzer=make_analyzer(max_n))` (analyzer 1-2 word phrases banata hai) → har abstract ki row ke top-10 phrases.

Tere asli numbers: unigram F1@10 = 0.0602, 1-2 gram = 0.1367. Overall limitation: TF-IDF meaning aur word order nahi samajhta, aur uske phrases sirf n-gram se bante hain.

---

## Chapter 4: Quiz (sab jawab ek message me)

1. Teen documents: D1 "cricket fun", D2 "cricket match match", D3 "football fun". Classic formula se D2 me "cricket" aur "match" ka TF-IDF nikalo (ln(3/2) = 0.405, ln 3 = 1.099 diya hai). Top keyword kaunsa hai?
2. Sirf 1 document ho to classic formula me saare TF-IDF scores kya aayenge, aur kyun?
3. App me document ko paragraphs me kyun todte hain? Is trick ki ek limitation batao.
4. Ek word ek hi paragraph me 10 baar aaya aur baaki me 0. Doosra word har paragraph me 1-1 baar aaya. Kiska IDF zyada hoga, aur kyun?
5. Evaluation me paragraphs ke bajaye 500 abstracts ka corpus kyun use kiya? Aur: scikit-learn aur classic formula ki ranking alag kyun aa sakti hai?

Jawab likho, check karunga. Phir Chapter 5 (RAKE) shuru.
Chapter 4 quiz ke short answers, taaki hand-calculation tere paas rahe: (1) cricket = 1 x 0.405 = 0.405, match = 2 x 1.099 = 2.197, top keyword **match**. (2) Saare scores **0**, kyunki ln(1/1) = 0. Baaki teen ke jawab Part B me hi hain, kabhi dobara padh lena.

## Chapter 5: RAKE

**5.1 Idea aur candidate phrases**

RAKE = Rapid Automatic Keyword Extraction. Idea: keyphrases aam taur par **stopwords aur punctuation ke beech ke tukde** hote hain. Isliye RAKE text ko inhi par tod deta hai, aur jo tukde bachte hain wahi candidate phrases hain.

Example: "The football match ended in a draw. The football match was fun."
Stopwords: the, in, a, was. Delimiter: full stop.

Todne ke baad candidates: **[football match ended]**, **[draw]**, **[football match]**, **[fun]**

Dhyan do: TF-IDF me candidates words ya n-grams the, yahan **phrases seedha text se bante hain**, aur koi dusra document ya corpus nahi chahiye.

**5.2 Scoring: degree aur frequency**

Har word ke liye do cheezein:
- **freq(w):** word kitni baar aaya.
- **deg(w):** word candidate phrases ke andar kitne words ke saath aaya (khud ko milake). Practically: jitne phrases me wo hai, un sab ki lambai ka sum.

```
word_score(w) = deg(w) / freq(w)
phrase_score  = sum of word_score of its words
```

Pseudocode:

```
candidates = split text at stopwords and punctuation
for each word w:
    freq[w] = count
    deg[w]  = sum of length of candidate phrases containing w
    score[w] = deg[w] / freq[w]
phrase_score = sum of score[w] for w in phrase
return top k phrases
```

Upar ke example par haath se:

| Word | freq | deg | deg/freq |
|---|---|---|---|
| football | 2 | 3 + 2 = 5 | 2.5 |
| match | 2 | 3 + 2 = 5 | 2.5 |
| ended | 1 | 3 | 3 |
| draw | 1 | 1 | 1 |
| fun | 1 | 1 | 1 |

Phrase scores: "football match ended" = 2.5 + 2.5 + 3 = **8**, "football match" = **5**, "draw" = 1, "fun" = 1.

Intuition: jo word aksar **doosre content words ke saath** aata hai wo technical term ka hissa lagta hai (high deg/freq). Jo akela aata hai uska score 1 ke aas-paas rehta hai.

Ek problem dikhi? "football match ended" (8) "football match" (5) se upar aa gaya, jabki "ended" keyword ka hissa nahi hona chahiye. RAKE ka score **words ka sum** hota hai, isliye **lambe phrases ko bias** milta hai.

**5.3 Tere code me, aur tere asli numbers**

`src/algorithms/rake.py`:

```python
text = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " ", text)   # hyphen -> space
rake = Rake(min_length=1, max_length=max_length)                  # max 4 words ka phrase
rake.extract_keywords_from_text(text)
ranked = rake.get_ranked_phrases_with_scores()
```

- Hyphen ko space isliye banaya ki RAKE ka default tokenizer "high-fidelity" ko "high" aur "fidelity" me tod deta.
- `max_length=4` bahut lambe phrases ko rokta hai.
- rake-nltk ke default metric (degree/frequency) aur stopword list ki details README ya docs se verify kar lena, mere paas pakki jaankari nahi hai.

Tere results:
- F1@10 = **0.2843**, TF-IDF 1-2 gram (0.1367) se kaafi upar.
- Phrase ki average lambai **2.83 words** hai, gold ki 2.42. Matlab RAKE ke phrases gold se lambe hain.
- Recall by length: 3+ words par **54.6%** (sabse acha), 1 word par sirf **2.3%**.
- 37 / 497 documents me F1@10 = 0.

Limitations: lambe phrases ka bias, single words kam milte hain, stopword list aur punctuation par poori tarah depend, word ka matlab nahi samajhta (sirf structure dekhta hai).

---

## Chapter 5: Quiz (sab jawab ek message me)

1. Text: "Rain stopped play. The cricket match was delayed." Stopwords: the, was. Candidate phrases, har word ka deg/freq score aur phrase scores nikalo. Top phrase kaunsa?
2. Upar ke football example me "football match ended" "football match" se upar kyun aaya? Isse RAKE ke baare me kya pata chalta hai?
3. Agar "was" ko stopword list se hata dein, to Q1 me kya badlega?
4. RAKE ko multiple documents ya corpus kyun nahi chahiye, jabki TF-IDF ko chahiye? Aur uska single-word gold par recall sirf 2.3% kyun hai?
5. Code me hyphen ko space se replace kyun kiya, aur `max_length=4` ka kya kaam hai?

Jawab likho, check karunga. Phir Chapter 6 (TextRank).
Chapter 5 quiz ke short answers, taaki hand-calculation tere paas rahe:
- Q1: candidates [rain stopped play], [cricket match], [delayed]. Words ke scores: rain, stopped, play = 3 each, cricket, match = 2 each, delayed = 1. Phrase scores: "rain stopped play" = **9**, "cricket match" = 4, "delayed" = 1. Top: **rain stopped play**.
- Q3: "was" stopword na ho to [cricket match was delayed] ek 4-word phrase ban jaata hai, har word ka score 4, phrase = **16**, aur wo top par aa jaata hai. Isse dikhta hai ki RAKE stopword list par kitna depend karta hai.

## Chapter 6: TextRank, Part A

**6.1 Word graph**

Graph = **nodes** (points) aur **edges** (unhe jodne wali lines). TextRank words ka graph banata hai:
- Node = ek candidate word (tere code me sirf noun aur adjective words, stopwords nahi).
- Edge = do words ke beech, agar wo text me paas paas aaye.

Example: "Solar panels produce clean energy." Tokens aur POS (maan lo): solar (adjective), panels (noun), produce (verb, node nahi banega), clean (adjective), energy (noun).

Tere code me window = 4 hai, yaani har word aage ke **3 tokens** se judta hai (verb "produce" bhi position gin-ti me aata hai, par node nahi banta). Edges: solar-panels, solar-clean, panels-clean, panels-energy, clean-energy.

Connections: solar 2, panels 3, clean 3, energy 2.

Pseudocode:

```
for i, word in enumerate(tokens):
    if word is candidate:
        for j in next 3 tokens after i:
            if tokens[j] is candidate and tokens[j] != word:
                add/increase edge(word, tokens[j])     # weight = kitni baar saath aaye
```

Tere code me: `build_word_graph()` in `textrank.py`.

**6.2 PageRank: idea aur formula**

Idea Google ka hai: ek web page important hai agar **important pages usse link karte hon**. Yahan: ek word important hai agar wo **important words se jura ho**. Matlab score "kitne links" se aur "kinse links" dono se banta hai.

Formula (simple version):

```
PR(w) = (1 - d)/N  +  d x sum over neighbors u of ( PR(u) / deg(u) )
```

- N = total nodes, deg(u) = u ke kitne neighbors, d = damping factor (tere code me 0.85, `alpha=0.85`).
- Matlab: har neighbor apna score apne sabhi neighbors me barabar baant deta hai, aur w ko uska hissa milta hai.

Upar ke graph par haath se. N = 4, shuru me sabka score 0.25, (1 - d)/N = 0.0375.

Iteration 1:
- solar = 0.0375 + 0.85 x (0.25/3 + 0.25/3) = **0.179**
- panels = 0.0375 + 0.85 x (0.25/2 + 0.25/3 + 0.25/2) = **0.321**
- clean = panels jaise hi = **0.321**
- energy = solar jaise hi = **0.179**

Ye process baar baar dohrate hain jab tak scores badalna band na kar dein. Mere hisaab se final tak: panels aur clean ≈ **0.295**, solar aur energy ≈ **0.205** (ye mera haath ka calculation hai, networkx ka exact output thoda alag ho sakta hai, uski stopping tolerance docs me verify kar lena).

Result ka matlab: panels aur clean ke connections zyada hain, to unka score bhi zyada. Yahi TextRank ka idea hai: jo word graph ke **center** me ho wo important.

Part B me aayega: **damping factor ka matlab, convergence, top words se phrase kaise banta hai, poora code, aur tere asli numbers**. Ready ho to **next** likho.
## Chapter 6, Part B

**6.3 Damping factor**

Formula me `d = 0.85` (tere code me `alpha=0.85`) ek "random surfer" ka idea hai. Surfer words ke graph par ghoomta hai:
- 85% (d) chance: wo kisi neighbor word par chala jaata hai.
- 15% (1-d) chance: wo kisi **bhi random word** par kood jaata hai.

Isi 15% se formula me `(1-d)/N` wala hissa aata hai. Ye kyun zaroori hai: agar graph ke kuch hisse aapas me jude hi na hon, to bina random jump ke wahan score atak jaata hai, aur scores ka ek hi pakka answer nahi milta. Random jump ye problem hata deta hai. 0.85 ek standard value hai, original PageRank aur TextRank papers me verify kar lena ki wahan kya use hui.

**6.4 Convergence**

Pichle message me panels ka score iteration 1 me 0.321 aaya tha. Ab aage dekho (haath ka calculation, rounded):

| Iteration | panels, clean | solar, energy |
|---|---|---|
| 0 (shuru) | 0.250 | 0.250 |
| 1 | 0.321 | 0.179 |
| 2 | 0.281 | 0.219 |
| 3 | 0.303 | 0.197 |
| 4 | 0.291 | 0.209 |
| 5 | 0.298 | 0.202 |
| aakhir (≈) | 0.295 | 0.205 |

Scores upar-neeche hote hue ek value ke paas pahunch jaate hain. Isi ko **convergence** kehte hain: jab scores badalna lagbhag band kar dein, tab ruk jao. Networkx ke default `max_iter` aur `tol` (kitne iteration, kitna chhota badlaav) docs se verify kar lena.

Ek aur baat: is chhote graph me score degree ke order me hi aaya (zyada connections = zyada score). Undirected graph me agar `d = 1` hota to score exactly degree ke proportional hota. Damping ke saath thoda alag hota hai, aur bade graph me "kinse jura hai" ka asar saaf dikhta hai.

**6.5 Words se phrases kaise bante hain**

PageRank sirf **words** ko score deta hai. Phrase banane ke liye tere code me:

```python
word_scores = nx.pagerank(G, alpha=0.85, weight="weight")
n_select = max(2 * top_k, len(word_scores) // 3)             # kitne top words lene hain
selected = set(sorted(word_scores, key=word_scores.get, reverse=True)[:n_select])
```

Phir text me left se right chalte hain. Jo selected words **lagatar** aate hain unhe jod ke phrase banate hain (max 4 words), aur **phrase score = uske words ke scores ka sum**.

Upar ke example me agar chaaron selected hon: text "solar panels produce clean energy" me "produce" selected nahi, to wo phrase tod deta hai. Phrases: "solar panels" = 0.205 + 0.295 = **0.500**, "clean energy" = 0.295 + 0.205 = **0.500**.

**6.6 Tere asli numbers aur limitations**

- F1@5 = **0.2893** aur F1@10 = **0.2974**. Dono jagah TextRank sabse upar hai (RAKE 0.2190 aur 0.2843).
- Average phrase lambai **2.00 words**. Recall by gold length: 2 words par **38.8%** (sabse acha), 3+ words par 31.3%, 1 word par 18.5%.
- 29 / 497 documents me F1@10 = 0.
- Pehle `n_select = max(top_k, ...)` tha. Usse 137 documents me 10 se kam phrases mile aur F1@10 = 0.2120 tha. Badal ke `2 * top_k` kiya to 17 documents bache aur F1@10 = **0.2974** hua.
- **Ye change maine test split ke numbers dekhkar kiya**, isliye TextRank ke numbers thode optimistic ho sakte hain. Viva me khud bata dena.

Limitations:
1. Window size (4), POS filter (noun/adjective), max phrase length (4): ye sab hamare chune hue parameters hain.
2. Phrase score words ka sum hai, isliye RAKE jaisa lambe phrases ka bias yahan bhi hai (par chhota).
3. Chhote text me graph chhota hota hai, to PageRank kam informative hota hai.
4. Corpus ka koi statistics use nahi hota (ye TF-IDF se fark hai).

---

## Chapter 6: Quiz (sab jawab ek message me, skip karna ho to likh dena)

1. Chain graph A-B, B-C (teen words). Kiske connections sabse zyada hain, aur kiska score sabse zyada hoga? Reason do.
2. Damping factor 0.85 ka matlab kya hai? `(1-d)/N` formula me kyun hai?
3. "machine learning model improves accuracy" me selected words {machine, learning, model} hain. Kaun sa phrase banega, aur uska score kaise nikalte hain?
4. Phrase score words ka sum hone se kya bias aata hai?
5. `n_select` ko `max(top_k, ...)` se `max(2 * top_k, ...)` karne par kya hua, aur is change ki ek honest limitation kya hai?
Chapter 6 quiz ke short answers: (1) chain A-B, B-C me **B** ke connections sabse zyada (2), isliye uska score sabse zyada. (3) "machine learning model" ek phrase banta hai, uska score = teeno words ke PageRank scores ka sum. (4) Lambe phrases ko bias milta hai. Damping aur `n_select` wale jawab Part B me hain.

## Chapter 7: Algorithms ka comparison

**7.1 Teeno ek nazar me**

| | TF-IDF | RAKE | TextRank |
|---|---|---|---|
| Family | statistical | rule-based | graph-based |
| Score ka source | word frequency + rarity (corpus ke documents me) | stopwords/punctuation se bane phrases + word co-occurrence | words ka graph + PageRank |
| Corpus chahiye? | **Haan** (multiple documents) | Nahi | Nahi |
| Candidates | words ya n-grams | stopword-to-stopword phrases | noun/adjective words, phir jude hue phrases |
| POS tagging? | Nahi (hamare version me) | Nahi | **Haan** |

**7.2 Strengths aur weaknesses (tere asli numbers ke saath)**

| | F1@5 | F1@10 | Avg phrase lambai | Docs me F1@10 = 0 |
|---|---|---|---|---|
| TF-IDF unigram | 0.0485 | 0.0602 | 1.06 | 309 |
| TF-IDF 1-2 gram | 0.1109 | 0.1367 | 1.41 | 150 |
| RAKE | 0.2190 | 0.2843 | 2.83 | 37 |
| TextRank | 0.2893 | 0.2974 | 2.00 | 29 |

(Gold phrases ki average lambai: 2.42 words.)

Recall@10, gold phrase ki lambai ke hisaab se:

| Gold phrase | TF-IDF uni | TF-IDF 1-2 | RAKE | TextRank |
|---|---|---|---|---|
| 1 word | **44.8%** | 30.7% | 2.3% | 18.5% |
| 2 words | 1.1% | 20.3% | 20.9% | **38.8%** |
| 3+ words | 0.1% | 3.7% | **54.6%** | 31.3% |

Isse ye pata chalta hai:
- **TF-IDF:** simple, fast, aur corpus me alag-alag documents ko alag karne me kaam ka (search/indexing ka idea). Par meaning aur word order nahi samajhta, aur phrases sirf n-gram se bante hain, isliye yahan sabse kamzor. Single-word gold par sabse acha (44.8%).
- **RAKE:** corpus nahi chahiye, simple rules, 3+ words wale phrases par sabse strong. Par single words almost miss, aur lambe phrases ko bias (avg 2.83 > gold 2.42). Stopword list par bahut depend (Chapter 5 ka "was" wala example).
- **TextRank:** is test me sabse acha, 2-word phrases par khaas kar. Par POS tagger chahiye (language-specific), aur window, POS filter, max phrase length, `n_select` hamare chune hue parameters hain.

**7.3 Kab kaunsa, aur ye comparison kitna bharosemand hai**

Guidance (ye mera judgment hai, sirf Inspec abstracts par test hua hai, doosre type ke text par check nahi kiya):
- **Bahut saare documents hain aur dekhna hai ki ek document baaki se kaise alag hai** (search, indexing): TF-IDF.
- **Ek akela chhota document, koi corpus nahi, jaldi chahiye:** RAKE.
- **Ek document, behtar phrase quality chahiye aur POS tagging affordable hai:** TextRank.

Comparison ki honest limitations (README aur viva me khud batana):
1. **Barabar nahi hai:** TF-IDF me noun-phrase/POS filter nahi hai, jabki RAKE aur TextRank me hai (RAKE me stopwords, TextRank me POS). Isliye TF-IDF ka kamzor score aanshik roop se is wajah se bhi ho sakta hai, sirf algorithm ki wajah se nahi.
2. **TextRank ke numbers optimistic ho sakte hain:** `n_select` change test split dekhkar kiya tha.
3. **Ek hi dataset:** Inspec = English, chhote abstracts (~135 words). Lambe documents par ranking alag ho sakti hai, ye mera guess hai, test nahi hua.
4. Teeno algorithms ke **top-10 overlap** ka app wale Step 7 me heatmap hai, jo dikhata hai ki teeno kitne words common chunte hain.

**Ek chhota concept:** sab methods **unsupervised** hain (koi training nahi, Inspec ke labels sirf score naapne ke liye). Supervised methods me labeled data se model train hota hai, wo Chapter 11 me sirf knowledge ke liye aayega.

---

## Chapter 7: Quiz (sab jawab ek message me, skip karna ho to bol dena)

1. Teeno algorithms ki family batao, aur har ek ke liye ek-ek line me bolo ki wo score kis se nikalta hai.
2. RAKE ko corpus nahi chahiye par TF-IDF ko chahiye. Kyun?
3. TextRank sabse acha F1 laya, par hum use "pakka best" kyun nahi keh sakte? Do wajah batao.
4. Tere results me RAKE 1-word gold par sirf 2.3% aur TF-IDF unigram 44.8% laya, par overall RAKE kaafi aage hai. Ye kaise ho sakta hai?
5. Tumhe ek akela 150-word ka text milta hai, koi corpus nahi. Kaun sa algorithm chunoge aur kyun? Aur: iske baare me tumhara jawab kis hisse me sirf andaaza hai?
Chapter 7 ke quiz ke short answers: (2) TF-IDF ko IDF ke liye alag-alag documents chahiye, RAKE sirf ek text ke andar ke structure se score deta hai. (3) TextRank ke `n_select` change ke baad numbers optimistic ho sakte hain, aur ek hi dataset (Inspec) par test hua hai. (4) Gold me sirf 525 / 3850 (≈14%) phrases single-word hain, baaki 86% multi-word, isliye single-word recall ka overall par kam asar padta hai. (5) 150-word ke akele text par kaun sa algorithm chalega, ye mera judgment hai, test nahi hua, wahi hissa andaaza hai.

## Chapter 8: Evaluation, Part A

**8.1 Ground truth aur dataset**

Program ka jawab sahi hai ya nahi, ye jaanne ke liye ek **answer key** chahiye, jise ground truth ya **gold keyphrases** kehte hain. Tere project me Inspec ke 500 test abstracts hain, aur tere run me `ordered_present_kp`, `keyphrases` aur `prmu` fields dikhe the.

- Document = `title + abstract`.
- Gold = sirf wo keyphrases jinka `prmu` tag `P` hai (present, yaani text me aate hain). Absent phrases text se nikalna in algorithms ke bas me nahi.
- Tere run me average **7.7 present gold phrases per document** aaye.
- 3 documents me koi present phrase nahi tha, isliye **497 documents** evaluate hue (`evaluate()` me `if not doc["gold"]: continue`).

**8.2 Precision, Recall, F1 @k**

Top-k predictions lo (k = 5 ya 10), gold se compare karo. `hits` = kitne predictions gold me mile.

```
Precision@k = hits / (top-k me kitne predictions the)
Recall@k    = hits / (gold phrases ki ginti)
F1@k        = 2 x P x R / (P + R)        (hits = 0 ho to F1 = 0)
```

Pseudocode (tere `precision_recall_f1_at_k` ka rough roop):

```
top = first k unique normalized predictions
gold_set = normalized gold phrases
hits = count of p in top that is in gold_set
```

Chhota example: gold = {kidney, trauma research, image segmentation, software package} (4 phrases). Top-5 predictions = [kidney, model, trauma research, element, polygonal].

- hits = 2 (kidney, trauma research)
- P@5 = 2/5 = **0.4**
- R@5 = 2/4 = **0.5**
- F1 = 2 x 0.4 x 0.5 / 0.9 = **0.444**

F1 simple average nahi, **harmonic mean** hai: agar P = 1 par R = 0.1, to average 0.55 hota, par F1 = **0.18**. Matlab ek bhi side kamzor ho to F1 gir jaata hai.

k badhane ka asar tere results me: RAKE ka recall 0.2146 → 0.3629 (@5 se @10), precision 0.2624 → 0.2597. TextRank: recall 0.2807 → 0.4030, precision 0.3469 → 0.2608. Pattern: k badhne par recall badhta hai, precision aam taur par ghatti hai.

Ek design choice (viva me bolna): precision ka denominator **top me asli predictions ki ginti** hai, k nahi. Agar algorithm ne k se kam phrases diye, to precision usi ginti par nikalta hai.

**8.3 Normalization aur macro average**

Problem: "Neural Networks" aur "neural network" ko program alag maanta. Isliye `normalize_phrase()` dono taraf (gold aur predictions) ko:
1. lowercase karta hai,
2. sirf letters/digits ke words rakhta hai (hyphen aur symbols hat jaate hain),
3. har word ko Porter stem karta hai.

Isse "Neural Networks" aur "neural network" ek ho jaate hain, aur "high-fidelity model" aur "high fidelity model" bhi. `tests/test_metrics.py` ke 8 tests (jo pass hue) yahi cheezein check karte hain.

Limitation: matching **exact phrase** par hai. "finite element" predict karke gold "finite element model" ko match nahi kar sakte, aur "kidney model" aur "model of kidney" bhi alag hain. Isliye scores strict hain.

**Macro average:** pehle har document ka P, R, F1 alag nikalte hain, phir sab documents ka average (har document ka barabar weight). Alternate hai micro average (saare phrases ek saath pool karke), jo lambe gold list wale documents ko zyada weight deta hai. Tere code me: `evaluate()` per-document sums ko `n_docs` se bhaagta hai.

Part B me aayega: **error analysis, per-length recall ka matlab, tere results table ka poora interpretation, aur evaluation ki limitations**. Ready ho to **next** likho.