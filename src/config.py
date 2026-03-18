import os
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

# Data knobs
MAX_CAST_MEMBERS = 3
MAX_KEYWORDS     = 5
MAX_GENRES       = 3
DIRECTOR_WEIGHT  = 3

# App default
TOP_N = 10