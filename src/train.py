"""
train.py 
Steps
-----
1. Load & preprocess the TMDB dataset (or built-in demo if CSVs absent).
2. Save movies_df to disk as a pickle for fast app startup.

Usage
-----
    python train.py            # build cache if not present
    python train.py --force    # force full rebuild
"""

import logging
import os
import sys
import time
import pickle

sys.path.insert(0, os.path.dirname(__file__))

from config import MODELS_DIR
from data_loader import load_and_preprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

CACHE_FILE = os.path.join(MODELS_DIR, "movies_df.pkl")


# ── Public API ─────────────────────────────────────────────────────────────────

def train(force: bool = False):
    """
    Load, preprocess and cache movies_df.
    Returns movies_df (DataFrame).
    """
    if not force and os.path.exists(CACHE_FILE):
        logger.info("Cache found — loading movies from disk.")
        with open(CACHE_FILE, "rb") as f:
            movies_df = pickle.load(f)
        logger.info("%d movies loaded from cache.", len(movies_df))
        return movies_df, None, None   # None, None keeps app.py signature compatible

    t0 = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)

    logger.info("Loading and preprocessing data ...")
    movies_df = load_and_preprocess()
    logger.info("%d movies loaded.", len(movies_df))

    logger.info("Saving cache to %s ...", CACHE_FILE)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(movies_df, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Done in %.1f s", time.time() - t0)
    return movies_df, None, None


def load_movies_only():
    """Returns only movies_df. Used by app.py."""
    movies_df, _, _ = train(force=False)
    return movies_df


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the Moodflicks movie cache.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cache exists.")
    args = parser.parse_args()
    train(force=args.force)