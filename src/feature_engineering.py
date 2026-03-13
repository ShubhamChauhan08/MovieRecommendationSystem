"""
feature_engineering.py — Builds the "soup" feature and TF-IDF matrix.

Design rationale
----------------
Content-based filtering works by representing every movie as a bag of
weighted tokens. We concatenate:

  - genres      (e.g. "action crime drama")
  - keywords    (plot tags from TMDB)
  - cast names  (spaces removed so "Tom Hanks" → "TomHanks", one token)
  - director    (repeated DIRECTOR_WEIGHT times to boost its influence)
  - overview    (free-text synopsis)

TF-IDF is then applied to this "soup" string.  We use a sparse matrix
internally so RAM stays manageable even for 50 000+ movies.

Optimisation notes
------------------
* `TfidfVectorizer` with `max_features` caps the vocabulary.
* The resulting matrix is kept as `scipy.sparse.csr_matrix` — never
  converted to a dense array unless the dataset is tiny.
* Cosine-similarity is computed lazily (per query) rather than pre-computing
  the full N×N matrix, which would be O(N²) in both time and memory.
"""

import logging

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import DIRECTOR_WEIGHT, TF_IDF_MAX_FEATURES

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame):
    """
    Parameters
    ----------
    df : pd.DataFrame
        Output of data_loader.load_and_preprocess().

    Returns
    -------
    tfidf_matrix : scipy.sparse matrix  (n_movies × n_features)
    vectorizer   : fitted TfidfVectorizer
    """
    logger.info("Building feature soup for %d movies …", len(df))
    df = df.copy()
    df["soup"] = df.apply(_build_soup, axis=1)

    logger.info("Fitting TF-IDF vectorizer (max_features=%d) …", TF_IDF_MAX_FEATURES)
    vectorizer = TfidfVectorizer(
        max_features=TF_IDF_MAX_FEATURES,
        ngram_range=(1, 2),   # unigrams + bigrams catch phrases like "serial killer"
        min_df=1,
        stop_words="english",
        sublinear_tf=True,    # apply log(1+tf) → dampens very frequent tokens
    )

    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    logger.info(
        "TF-IDF matrix shape: %s  (%.1f MB sparse)",
        tfidf_matrix.shape,
        tfidf_matrix.data.nbytes / 1e6,
    )
    return tfidf_matrix, vectorizer


# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────

def _build_soup(row: pd.Series) -> str:
    """
    Combine all signal fields into a single whitespace-separated string.

    Director tokens are repeated to amplify their weight in the TF-IDF space.
    """
    parts = []

    # Structured metadata
    parts.extend(row.get("genres",   []) or [])
    parts.extend(row.get("keywords", []) or [])
    parts.extend(row.get("cast",     []) or [])

    # Boost director
    director = row.get("director", "") or ""
    if director:
        parts.extend([director] * DIRECTOR_WEIGHT)

    # Free-text overview — already lower-cased by vectorizer's analyzer
    overview = row.get("overview", "") or ""
    parts.append(overview.lower())

    return " ".join(parts)
