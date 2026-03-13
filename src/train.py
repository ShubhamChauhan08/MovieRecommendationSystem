"""
train.py — Orchestrates the full training pipeline.

Run this once to build and cache the model artefacts:
    python train.py

Subsequent calls to the Streamlit app or the CLI will load from cache.
"""

import logging
import os
import sys
import time

# Allow imports from src/ when run directly
sys.path.insert(0, os.path.dirname(__file__))

from config import MODELS_DIR
from data_loader import load_and_preprocess
from feature_engineering import build_feature_matrix
from model_io import save_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def train(force: bool = False) -> tuple:
    """
    Full pipeline: load → preprocess → featurise → save.

    Parameters
    ----------
    force : Re-train even if artefacts already exist.

    Returns
    -------
    (movies_df, tfidf_matrix, vectorizer)
    """
    from model_io import artifacts_exist, load_artifacts

    if not force and artifacts_exist():
        logger.info("Artefacts already exist — loading from cache (use force=True to retrain).")
        return load_artifacts()

    t0 = time.time()

    # Step 1 — Load & preprocess
    logger.info("=" * 55)
    logger.info("STEP 1 / 3 — Data loading and preprocessing")
    logger.info("=" * 55)
    movies_df = load_and_preprocess()

    # Step 2 — Feature engineering
    logger.info("=" * 55)
    logger.info("STEP 2 / 3 — Feature engineering (TF-IDF)")
    logger.info("=" * 55)
    tfidf_matrix, vectorizer = build_feature_matrix(movies_df)

    # Step 3 — Serialise
    logger.info("=" * 55)
    logger.info("STEP 3 / 3 — Saving artefacts")
    logger.info("=" * 55)
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_artifacts(movies_df, tfidf_matrix, vectorizer)

    elapsed = time.time() - t0
    logger.info("Pipeline complete in %.1f s ✓", elapsed)
    return movies_df, tfidf_matrix, vectorizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the movie recommendation model.")
    parser.add_argument("--force", action="store_true", help="Re-train even if cache exists.")
    args = parser.parse_args()

    train(force=args.force)
