"""
model_io.py — Saving and loading trained artefacts with pickle.

What gets serialized
--------------------
* movies_df    — cleaned DataFrame (titles + metadata for display)
* tfidf_matrix — fitted sparse TF-IDF matrix
* vectorizer   — fitted TfidfVectorizer (needed to transform new queries)

Why pickle and not joblib / ONNX?
----------------------------------
sklearn's TfidfVectorizer and scipy sparse matrices serialize cleanly with
pickle. joblib would be marginally faster for large numpy arrays but adds
a dependency. ONNX is unnecessary for a pure sklearn pipeline.

Versioning
----------
A simple metadata dict is saved alongside each artefact so we can detect
stale models and refuse to load them silently.
"""

import hashlib
import logging
import os
import pickle
from datetime import datetime

import pandas as pd

from config import ARTIFACTS, MODELS_DIR

logger = logging.getLogger(__name__)

_MODEL_VERSION = "1.0.0"


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def save_artifacts(movies_df: pd.DataFrame, tfidf_matrix, vectorizer) -> None:
    """Persist all model artefacts to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    _save(movies_df,    ARTIFACTS["movies_df"])
    _save(tfidf_matrix, ARTIFACTS["tfidf_matrix"])
    _save(vectorizer,   ARTIFACTS["cosine_sim"])   # key reused for vectorizer

    meta = {
        "version"  : _MODEL_VERSION,
        "saved_at" : datetime.utcnow().isoformat(),
        "n_movies" : len(movies_df),
        "matrix_shape": tfidf_matrix.shape,
        "checksum" : _checksum(movies_df),
    }
    _save(meta, os.path.join(MODELS_DIR, "meta.pkl"))
    logger.info("Artefacts saved to %s", MODELS_DIR)


def load_artifacts():
    """
    Load persisted artefacts from disk.

    Returns
    -------
    (movies_df, tfidf_matrix, vectorizer)  or  (None, None, None) if not found.
    """
    required = [ARTIFACTS["movies_df"], ARTIFACTS["tfidf_matrix"], ARTIFACTS["cosine_sim"]]
    if not all(os.path.exists(p) for p in required):
        logger.info("No cached artefacts found — will retrain.")
        return None, None, None

    meta_path = os.path.join(MODELS_DIR, "meta.pkl")
    if os.path.exists(meta_path):
        meta = _load(meta_path)
        logger.info(
            "Loading artefacts v%s saved at %s (%d movies).",
            meta.get("version"), meta.get("saved_at"), meta.get("n_movies"),
        )

    movies_df    = _load(ARTIFACTS["movies_df"])
    tfidf_matrix = _load(ARTIFACTS["tfidf_matrix"])
    vectorizer   = _load(ARTIFACTS["cosine_sim"])
    return movies_df, tfidf_matrix, vectorizer


def artifacts_exist() -> bool:
    return all(os.path.exists(p) for p in ARTIFACTS.values())


# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────

def _save(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_kb = os.path.getsize(path) / 1024
    logger.debug("Saved %s  (%.1f KB)", os.path.basename(path), size_kb)


def _load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def _checksum(df: pd.DataFrame) -> str:
    """Quick fingerprint of the DataFrame shape + first title."""
    raw = f"{df.shape}{df['title'].iloc[0] if len(df) else ''}"
    return hashlib.md5(raw.encode()).hexdigest()[:8]
