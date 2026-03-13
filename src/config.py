"""
config.py — Central configuration for the Movie Recommendation System.

All tunable parameters live here so nothing is hard-coded across modules.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

MOVIES_CSV  = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join(DATA_DIR, "tmdb_5000_credits.csv")

ARTIFACTS = {
    "movies_df"   : os.path.join(MODELS_DIR, "movies_df.pkl"),
    "cosine_sim"  : os.path.join(MODELS_DIR, "cosine_sim.pkl"),
    "tfidf_matrix": os.path.join(MODELS_DIR, "tfidf_matrix.pkl"),
}

# ── Feature-engineering knobs ─────────────────────────────────────────────────
MAX_CAST_MEMBERS    = 3      # top-N cast members to keep per movie
MAX_KEYWORDS        = 5      # top-N plot keywords to keep
MAX_GENRES          = 3      # top-N genres to keep
DIRECTOR_WEIGHT     = 3      # repeat director name N times to boost weight
TF_IDF_MAX_FEATURES = 15_000 # vocabulary cap → controls RAM vs recall trade-off

# ── Recommendation knobs ──────────────────────────────────────────────────────
TOP_N = 5          # default number of recommendations to return
SCORE_THRESHOLD = 0.0  # minimum cosine-similarity score to surface a result
