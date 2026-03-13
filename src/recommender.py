"""
recommender.py — Content-based recommendation engine.
"""

import logging
from difflib import get_close_matches

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import SCORE_THRESHOLD, TOP_N

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

class MovieNotFoundError(Exception):
    """Raised when the queried title cannot be matched."""


def _safe_str(val) -> str:
    """Convert any value (including pandas Series) to a plain string."""
    if isinstance(val, pd.Series):
        return str(val.iloc[0]) if len(val) > 0 else ""
    if isinstance(val, list):
        return val[0] if val else ""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val)


def _resolve_index(title: str, df: pd.DataFrame) -> int:
    """
    Return the integer position (iloc index) for *title*.
    Resolution: exact match → fuzzy match → raise MovieNotFoundError.
    """
    # Build a plain Python list of lowercase strings — avoids all pandas .str issues
    titles_raw   = df["title"].values.tolist()
    titles_lower = [_safe_str(t).lower() for t in titles_raw]
    title_lower  = title.strip().lower()

    # 1. Exact match
    for pos, t in enumerate(titles_lower):
        if t == title_lower:
            return pos          # iloc position

    # 2. Fuzzy match
    candidates = get_close_matches(title_lower, titles_lower, n=1, cutoff=0.6)
    if candidates:
        pos = titles_lower.index(candidates[0])
        logger.info("Fuzzy match: '%s' → '%s'", title, titles_raw[pos])
        return pos

    # 3. Not found
    suggestions = get_close_matches(title_lower, titles_lower, n=3, cutoff=0.3)
    raise MovieNotFoundError(
        f"Movie '{title}' not found. Try: {[_safe_str(titles_raw[titles_lower.index(s)]) for s in suggestions]}"
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def get_recommendations(
    title: str,
    df: pd.DataFrame,
    tfidf_matrix,
    top_n: int = TOP_N,
    score_threshold: float = SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Return the top-N most similar movies to *title*."""

    # 1. Resolve query position
    pos = _resolve_index(title, df)

    # 2. Cosine similarity (lazy — O(n·k) not O(n²))
    query_vec  = tfidf_matrix[pos]
    sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # 3. Rank, exclude self
    sim_scores[pos] = -1.0
    ranked = np.argsort(sim_scores)[::-1]
    ranked = [i for i in ranked if sim_scores[i] >= score_threshold][:top_n]

    if not ranked:
        return pd.DataFrame()

    # 4. Build results — sanitize every cell to a plain Python type
    rows = []
    for rank, i in enumerate(ranked, start=1):
        row = df.iloc[i]
        genres  = row.get("genres",   []) if hasattr(row, "get") else row["genres"]
        cast    = row.get("cast",     []) if hasattr(row, "get") else row["cast"]
        rows.append({
            "rank"            : rank,
            "title"           : _safe_str(row["title"]),
            "genres"          : ", ".join(genres) if isinstance(genres, list) else _safe_str(genres),
            "director"        : _safe_str(row.get("director", "")),
            "cast"            : ", ".join(cast)   if isinstance(cast,   list) else _safe_str(cast),
            "similarity_score": round(float(sim_scores[i]), 4),
            "vote_average"    : _safe_str(row.get("vote_average", "N/A")),
            "overview"        : _safe_str(row.get("overview", "")),
        })

    return pd.DataFrame(rows)


def fuzzy_search(query: str, df: pd.DataFrame, n: int = 5) -> list:
    """Return up to *n* titles that closely match *query* (for autocomplete)."""
    titles = [_safe_str(t) for t in df["title"].values.tolist()]
    # Filter out empty strings
    titles = [t for t in titles if t]
    return get_close_matches(query, titles, n=n, cutoff=0.4)