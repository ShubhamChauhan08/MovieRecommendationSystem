"""
mood_recommender.py — Mood & taste-based movie recommendation engine.
"""

import ast
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Mood → genre/keyword mapping ──────────────────────────────────────────────
MOOD_MAP = {
    "😄 Happy & Fun": {
        "genres":   ["comedy", "animation", "family", "musical"],
        "keywords": ["funny", "feel-good", "lighthearted", "friendship", "humor"],
        "min_rating": 6.5, "color": "#f59e0b",
        "desc": "Uplifting films that'll make you smile"
    },
    "🔥 Thrilled & Excited": {
        "genres":   ["action", "thriller", "adventure"],
        "keywords": ["chase", "explosion", "fight", "spy", "heist", "escape"],
        "min_rating": 6.8, "color": "#ef4444",
        "desc": "High-octane films with non-stop energy"
    },
    "😢 Emotional & Deep": {
        "genres":   ["drama", "romance"],
        "keywords": ["love", "loss", "grief", "family", "redemption", "sacrifice"],
        "min_rating": 7.0, "color": "#8b5cf6",
        "desc": "Films that touch your heart and soul"
    },
    "🌌 Mind-Blown": {
        "genres":   ["science fiction", "mystery", "fantasy"],
        "keywords": ["mind-bending", "twist", "alternate reality", "time travel", "dystopia"],
        "min_rating": 7.0, "color": "#06b6d4",
        "desc": "Films that flip your perspective"
    },
    "😱 Scared & Spooked": {
        "genres":   ["horror", "thriller"],
        "keywords": ["supernatural", "monster", "haunted", "survival", "fear", "suspense"],
        "min_rating": 6.5, "color": "#374151",
        "desc": "Films that'll keep you up at night"
    },
    "🗺️ Epic Adventure": {
        "genres":   ["adventure", "fantasy", "action"],
        "keywords": ["quest", "journey", "hero", "war", "exploration", "battle"],
        "min_rating": 7.0, "color": "#10b981",
        "desc": "Grand stories of journeys and heroes"
    },
    "🤣 Just Laugh": {
        "genres":   ["comedy"],
        "keywords": ["slapstick", "parody", "satire", "hilarious", "absurd"],
        "min_rating": 6.0, "color": "#f97316",
        "desc": "Pure comedy, no thinking required"
    },
    "🧠 Smart & Thoughtful": {
        "genres":   ["drama", "biography", "history", "documentary"],
        "keywords": ["based on true story", "political", "philosophical", "intellectual"],
        "min_rating": 7.5, "color": "#64748b",
        "desc": "Films that make you think long after"
    },
    "❤️ Romantic": {
        "genres":   ["romance", "drama"],
        "keywords": ["love story", "relationship", "passion", "wedding", "heartbreak"],
        "min_rating": 6.5, "color": "#ec4899",
        "desc": "Stories of love in all its forms"
    },
    "🚀 Sci-Fi & Future": {
        "genres":   ["science fiction"],
        "keywords": ["space", "robot", "artificial intelligence", "alien", "future"],
        "min_rating": 6.8, "color": "#3b82f6",
        "desc": "Visions of tomorrow and beyond"
    },
}

GENRE_OPTIONS = [
    "Action", "Adventure", "Animation", "Biography", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Horror",
    "Mystery", "Romance", "Science Fiction", "Thriller", "Western",
    "Musical", "History", "Family", "Sport", "War"
]

ERA_MAP = {
    "Classic (pre-1990)": (1900, 1989),
    "90s & 2000s":        (1990, 2009),
    "Modern (2010+)":     (2010, 2030),
    "Any era":            (1900, 2030),
}


# ── Public API ─────────────────────────────────────────────────────────────────

def recommend_by_mood(df, mood, top_n=10, era="Any era", exclude_titles=None):
    cfg = MOOD_MAP.get(mood)
    if cfg is None:
        return pd.DataFrame()
    return _score_and_rank(
        df=df,
        genres=cfg["genres"],
        keywords=cfg["keywords"],
        min_rating=cfg["min_rating"],
        top_n=top_n,
        era=era,
        exclude_titles=exclude_titles or [],
    )


def recommend_by_vibe(df, genres, min_rating=6.0, top_n=10, era="Any era", sort_by="score"):
    return _score_and_rank(
        df=df,
        genres=[g.lower() for g in genres],
        keywords=[],
        min_rating=min_rating,
        top_n=top_n,
        era=era,
        sort_by=sort_by,
    )


def recommend_by_taste(df, liked_genres, disliked_genres, pace, length, min_rating, top_n=10):
    pace_kw = {
        "Fast-paced": ["action", "chase", "fight", "explosion", "heist"],
        "Slow burn":  ["atmospheric", "psychological", "introspective"],
        "Either":     [],
    }.get(pace, [])

    runtime_range = {
        "Short (<90 min)":  (0,   90),
        "Standard":         (85, 150),
        "Epic (>150 min)":  (150, 999),
        "Any":              (0,   999),
    }.get(length, (0, 999))

    result = _score_and_rank(
        df=df,
        genres=[g.lower() for g in liked_genres],
        keywords=pace_kw,
        min_rating=min_rating,
        top_n=top_n * 3,
        era="Any era",
        disliked_genres=[g.lower() for g in disliked_genres],
    )

    if result.empty:
        return result

    if "runtime" in result.columns:
        rt = pd.to_numeric(result["runtime"], errors="coerce").fillna(100)
        mask = (rt >= runtime_range[0]) & (rt <= runtime_range[1])
        result = result[mask]

    return result.head(top_n).reset_index(drop=True)


# ── Core scoring engine ────────────────────────────────────────────────────────

def _safe_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:    return ast.literal_eval(val)
        except: return [val]
    return []


def _safe_float(val, default=0.0):
    try:    return float(val)
    except: return default


def _score_and_rank(
    df, genres, keywords, min_rating, top_n,
    era="Any era", sort_by="score",
    disliked_genres=None, exclude_titles=None,
):
    disliked_genres = [g.lower() for g in (disliked_genres or [])]
    exclude_titles  = [str(t).lower() for t in (exclude_titles or [])]

    # ── CRITICAL: reset index immediately so it's always 0,1,2,... ───────────
    work = df.copy().reset_index(drop=True)

    # ── Rating filter ──────────────────────────────────────────────────────────
    work["_rating"] = work["vote_average"].apply(lambda v: _safe_float(v))
    work = work[work["_rating"] >= min_rating].reset_index(drop=True)

    # ── Era filter ─────────────────────────────────────────────────────────────
    yr_min, yr_max = ERA_MAP.get(era, (1900, 2030))
    if "release_date" in work.columns:
        work["_year"] = pd.to_datetime(
            work["release_date"], errors="coerce"
        ).dt.year.fillna(2000).astype(int)
        work = work[
            (work["_year"] >= yr_min) & (work["_year"] <= yr_max)
        ].reset_index(drop=True)

    # ── Exclude titles ─────────────────────────────────────────────────────────
    if exclude_titles:
        mask = ~work["title"].astype(str).str.lower().isin(exclude_titles)
        work = work[mask].reset_index(drop=True)

    if work.empty:
        return pd.DataFrame()

    # ── Genre score ────────────────────────────────────────────────────────────
    def genre_score(genres_val):
        g = [x.lower() for x in _safe_list(genres_val)]
        hits    = sum(1 for genre in genres    if any(genre in gi for gi in g))
        penalty = sum(1 for dg   in disliked_genres if any(dg in gi for gi in g))
        return (hits / max(len(genres), 1)) - (penalty * 0.3)

    # ── Keyword score ──────────────────────────────────────────────────────────
    def kw_score(row_tuple):
        kws_val, ov_val = row_tuple
        kws      = [x.lower() for x in _safe_list(kws_val)]
        combined = " ".join(kws) + " " + str(ov_val).lower()
        if not keywords:
            return 0.5
        hits = sum(1 for kw in keywords if kw in combined)
        return hits / len(keywords)

    genre_scores = work["genres"].apply(genre_score).values
    work = work[genre_scores > 0].reset_index(drop=True)
    genre_scores = genre_scores[genre_scores > 0]

    if work.empty:
        return pd.DataFrame()

    kw_pairs  = list(zip(work["keywords"].tolist() if "keywords" in work.columns else [""] * len(work),
                         work["overview"].fillna("").tolist()))
    kw_scores = [kw_score(p) for p in kw_pairs]

    rating_norm = work["_rating"].values / 10.0

    if "popularity" in work.columns:
        pop = pd.to_numeric(work["popularity"], errors="coerce").fillna(0).values
        pop_min, pop_max = pop.min(), pop.max()
        pop_norm = (pop - pop_min) / (pop_max - pop_min + 1e-9)
    else:
        pop_norm = np.full(len(work), 0.5)

    final_scores = (
        genre_scores * 0.35 +
        np.array(kw_scores) * 0.25 +
        rating_norm * 0.28 +
        pop_norm * 0.12
    )

    work["_score"] = final_scores

    sort_col = "_rating" if sort_by == "rating" else "_score"
    work = work.sort_values(sort_col, ascending=False).head(top_n).reset_index(drop=True)

    # ── Build output as plain Python lists — avoids ALL index type issues ─────
    def clean_list(val):
        lst = _safe_list(val)
        return ", ".join(str(x) for x in lst[:4]) if lst else ""

    n = len(work)

    titles    = [str(work.at[i, "title"])         for i in range(n)]
    genres_o  = [clean_list(work.at[i, "genres"]) for i in range(n)]
    overviews = [str(work.at[i, "overview"]) if pd.notna(work.at[i, "overview"]) else ""
                 for i in range(n)]
    ratings   = [round(float(work.at[i, "_rating"]), 1)    for i in range(n)]
    matches   = [round(float(work.at[i, "_score"]) * 100, 1) for i in range(n)]

    years = []
    if "_year" in work.columns:
        for i in range(n):
            try:    years.append(str(int(work.at[i, "_year"])))
            except: years.append("N/A")
    else:
        years = ["N/A"] * n

    out = pd.DataFrame({
        "title"       : titles,
        "genres"      : genres_o,
        "overview"    : overviews,
        "vote_average": ratings,
        "match_score" : matches,
        "year"        : years,
    })

    if "director" in work.columns:
        out["director"] = [str(work.at[i, "director"])
                           if pd.notna(work.at[i, "director"]) else ""
                           for i in range(n)]

    if "cast" in work.columns:
        out["cast"] = [clean_list(work.at[i, "cast"]) for i in range(n)]

    if "runtime" in work.columns:
        rt_vals = []
        for i in range(n):
            v = work.at[i, "runtime"]
            try:    rt_vals.append(str(int(float(v))))
            except: rt_vals.append("0")
        out["runtime"] = rt_vals

    return out