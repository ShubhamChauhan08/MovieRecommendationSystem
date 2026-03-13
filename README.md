# 🎬 Movie Recommendation System
**Content-Based Filtering · TMDB Dataset · TF-IDF + Cosine Similarity**

---

## Architecture overview

```
movie_recommender/
├── src/
│   ├── config.py              ← All tunable knobs in one place
│   ├── data_loader.py         ← Ingestion + preprocessing pipeline
│   ├── feature_engineering.py ← Soup builder + TF-IDF vectoriser
│   ├── recommender.py         ← Cosine similarity + ranking engine
│   ├── model_io.py            ← pickle serialisation / deserialisation
│   ├── train.py               ← Orchestrates the full pipeline
│   ├── app.py                 ← Streamlit web interface
│   └── cli.py                 ← Command-line interface
├── data/                      ← Place Kaggle CSVs here
├── models/                    ← Auto-created; stores .pkl artefacts
├── notebooks/
│   └── Movie_Recommender_Colab.ipynb
├── requirements.txt
└── README.md
```

---

## Quick start

### 1 · Install dependencies
```bash
pip install -r requirements.txt
```

### 2 · Get the data (optional)
Download from Kaggle:  
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Place both files inside `data/`:
```
data/
  tmdb_5000_movies.csv
  tmdb_5000_credits.csv
```
> **No Kaggle account?** The system falls back to a 20-movie demo dataset automatically.

### 3 · Train the model
```bash
python src/train.py
```

### 4a · Streamlit UI
```bash
streamlit run src/app.py
```

### 4b · CLI
```bash
python src/cli.py "Inception"
python src/cli.py "The Dark Knight" --top-n 10
```

### Google Colab
Open `notebooks/Movie_Recommender_Colab.ipynb` in Colab and run all cells.

---

## Step-by-step explanation

### Step 1 — Data loading (`data_loader.py`)

The TMDB dataset ships as two CSVs:

| File | Key columns |
|------|-------------|
| `tmdb_5000_movies.csv` | id, title, overview, genres (JSON), keywords (JSON), vote_average, popularity |
| `tmdb_5000_credits.csv` | movie_id, cast (JSON), crew (JSON) |

**What the code does:**
1. Reads both CSVs with `pandas.read_csv`.
2. Merges on `id` (inner join → only movies present in both files).
3. Parses JSON-string columns with `ast.literal_eval` → Python lists.
4. Extracts the director from the crew list (`job == "Director"`).
5. Collapses spaces in multi-word names (`"Tom Hanks"` → `"TomHanks"`) so TF-IDF treats them as a single token.
6. Drops duplicates and rows missing essential columns.

### Step 2 — Feature engineering (`feature_engineering.py`)

**The "soup" string**  
Each movie is reduced to a single whitespace-separated string:

```
genres + keywords + cast + director(×3) + overview
```

Repeating the director's name boosts its TF-IDF weight, encoding the intuition that *director style* is a strong signal for similarity.

**TF-IDF vectorisation**  
`TfidfVectorizer` with:
- `max_features=15_000` — caps vocabulary; limits RAM.
- `ngram_range=(1, 2)` — captures bigrams like "serial killer".
- `sublinear_tf=True` — applies `log(1+tf)` to dampen very common tokens.
- `stop_words="english"` — removes noise words.

The result is a **sparse** `(n_movies × n_features)` matrix stored as a `scipy.sparse.csr_matrix`.

### Step 3 — Recommendation engine (`recommender.py`)

**Cosine similarity (lazy)**  
Instead of pre-computing the full N×N similarity matrix (O(N²) memory), we compute similarity for a single query row on-the-fly:

```python
sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
```

For 5 000 movies this takes < 50 ms. For 50 000 movies it is still tractable (~500 ms).

**Tie-breaking**  
When similarity scores are equal, results are implicitly ordered by their position in the DataFrame (which is correlated with `vote_average` after sorting during load).

**Fuzzy title matching**  
`difflib.get_close_matches` resolves typos and partial matches before any vectorised operation.

### Step 4 — Serialisation (`model_io.py`)

Three objects are pickled:

| Artefact | File | Why |
|----------|------|-----|
| `movies_df` | `models/movies_df.pkl` | Metadata for display |
| `tfidf_matrix` | `models/tfidf_matrix.pkl` | Sparse feature vectors |
| `vectorizer` | `models/cosine_sim.pkl` | Needed to transform new query strings |

A lightweight `meta.pkl` stores version, timestamp, and an MD5 checksum so stale caches can be detected.

### Step 5 — Web interface (`app.py`)

Streamlit features used:
- `@st.cache_resource` — model loaded once per server process, not per request.
- `st.text_input` + `st.selectbox` — query box with fuzzy autocomplete.
- `st.slider` (sidebar) — live top-N control.
- Custom CSS injected via `st.markdown(unsafe_allow_html=True)`.

---

## Optimisation for large datasets

| Technique | Where | Benefit |
|-----------|-------|---------|
| Sparse TF-IDF matrix | `feature_engineering.py` | 10–50× less RAM vs dense |
| `max_features` cap | `config.py` | Trades recall for speed/memory |
| Lazy cosine similarity | `recommender.py` | O(n·k) vs O(n²) |
| Pickle with `HIGHEST_PROTOCOL` | `model_io.py` | Fastest serialisation |
| `@st.cache_resource` | `app.py` | Model loaded once per server |
| `sublinear_tf=True` | `feature_engineering.py` | Better scaling on term freq |

For datasets > 100 000 movies, consider:
- **Approximate Nearest Neighbours** (Annoy, FAISS) instead of exact cosine.
- **Dimensionality reduction** (TruncatedSVD / LSA) before similarity search.
- **Pre-computed similarity** stored in a vector database (Qdrant, Weaviate).

---

## Configuration reference (`config.py`)

| Parameter | Default | Effect |
|-----------|---------|--------|
| `MAX_CAST_MEMBERS` | 3 | Fewer cast tokens → faster, less overfit to star power |
| `MAX_KEYWORDS` | 5 | Limit noisy long-tail keywords |
| `DIRECTOR_WEIGHT` | 3 | How strongly director style influences recommendations |
| `TF_IDF_MAX_FEATURES` | 15 000 | Vocabulary size cap |
| `TOP_N` | 5 | Default recommendations returned |

---

## License
MIT
