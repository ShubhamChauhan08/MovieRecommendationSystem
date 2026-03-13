"""
data_loader.py — Data ingestion and preprocessing pipeline.

Steps
-----
1. Load movies + credits CSVs (or fall back to a synthetic demo dataset).
2. Merge on movie title.
3. Parse JSON-string columns (genres, keywords, cast, crew) → Python lists.
4. Extract the director from the crew list.
5. Return a clean, typed DataFrame ready for feature engineering.
"""

import ast
import logging
import os

import numpy as np
import pandas as pd

from config import (
    CREDITS_CSV,
    MAX_CAST_MEMBERS,
    MAX_GENRES,
    MAX_KEYWORDS,
    MOVIES_CSV,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def load_and_preprocess() -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Returns
    -------
    pd.DataFrame
        Columns: title, genres, keywords, cast, director, overview, vote_average,
                 release_date, runtime, popularity.
    """
    if _real_data_available():
        logger.info("Loading TMDB dataset from CSV files …")
        df = _load_tmdb()
    else:
        logger.warning(
            "CSV files not found — generating synthetic demo dataset.\n"
            "Place tmdb_5000_movies.csv and tmdb_5000_credits.csv in ./data/ "
            "for real recommendations."
        )
        df = _generate_demo_dataset()

    df = _clean(df)
    logger.info("Preprocessing complete — %d movies loaded.", len(df))
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────

def _real_data_available() -> bool:
    return os.path.exists(MOVIES_CSV) and os.path.exists(CREDITS_CSV)


def _load_tmdb() -> pd.DataFrame:
    movies  = pd.read_csv(MOVIES_CSV)
    credits = pd.read_csv(CREDITS_CSV)

    # The credits file uses 'movie_id' in some versions and 'id' in others
    if "movie_id" in credits.columns:
        credits.rename(columns={"movie_id": "id"}, inplace=True)

    df = movies.merge(credits, on="id", how="inner", suffixes=("", "_credits"))

    # Resolve duplicate 'title' columns produced by the merge
    if "title_credits" in df.columns:
        df.drop(columns=["title_credits"], inplace=True)

    return df


def _safe_parse(value):
    """Safely evaluate a stringified Python literal."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []


def _extract_names(obj, key: str = "name", limit: int = None) -> list[str]:
    """Parse a JSON-string list-of-dicts and return 'name' values."""
    parsed = _safe_parse(obj) if isinstance(obj, str) else obj
    if not isinstance(parsed, list):
        return []
    names = [item[key] for item in parsed if isinstance(item, dict) and key in item]
    return names[:limit] if limit else names


def _extract_director(crew_value) -> str:
    crew = _safe_parse(crew_value) if isinstance(crew_value, str) else crew_value
    if not isinstance(crew, list):
        return ""
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            return member.get("name", "")
    return ""


def _sanitize_name(name: str) -> str:
    """Remove spaces so 'Tom Hanks' → 'TomHanks' (treated as one token by TF-IDF)."""
    return name.replace(" ", "").lower()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    # ── Column normalisation ───────────────────────────────────────────────────
    col_map = {
        "original_title": "title",
        "vote_average_x": "vote_average",
    }
    df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}, inplace=True)

    # 'crew' is only required when director hasn't been pre-extracted
    if "director" not in df.columns:
        required = ["title", "overview", "genres", "keywords", "cast", "crew"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    # ── Parse JSON string columns (only if they contain raw strings) ──────────
    def _maybe_parse(val, extractor, limit):
        if isinstance(val, list):
            return val[:limit] if limit else val
        return extractor(val)

    df["genres"]   = df["genres"].apply(lambda x: _maybe_parse(x, lambda v: _extract_names(v, limit=MAX_GENRES), MAX_GENRES))
    df["keywords"] = df["keywords"].apply(lambda x: _maybe_parse(x, lambda v: _extract_names(v, limit=MAX_KEYWORDS), MAX_KEYWORDS))
    df["cast"]     = df["cast"].apply(lambda x: _maybe_parse(x, lambda v: _extract_names(v, limit=MAX_CAST_MEMBERS), MAX_CAST_MEMBERS))

    if "crew" in df.columns:
        df["director"] = df["crew"].apply(_extract_director)
    elif "director" not in df.columns:
        df["director"] = ""

    # ── Sanitise text ─────────────────────────────────────────────────────────
    df["overview"] = df["overview"].fillna("").str.strip()

    # Collapse spaces in multi-word names so TF-IDF treats them as one token
    for col in ["genres", "keywords", "cast"]:
        df[col] = df[col].apply(
            lambda lst: [_sanitize_name(n) for n in lst] if isinstance(lst, list) else []
        )
    df["director"] = df["director"].apply(lambda d: _sanitize_name(d) if isinstance(d, str) else "")

    # ── Drop unusable rows ────────────────────────────────────────────────────
    df.drop_duplicates(subset="title", inplace=True)
    df.reset_index(drop=True, inplace=True)

    keep = [
        "title", "overview", "genres", "keywords", "cast", "director",
        "vote_average", "release_date", "runtime", "popularity",
    ]
    keep = [c for c in keep if c in df.columns]
    return df[keep]


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic demo data (used when CSVs are absent)
# ──────────────────────────────────────────────────────────────────────────────

_DEMO_MOVIES = [
    {
        "title": "The Dark Knight",
        "overview": "Batman raises the stakes in his war on crime with the help of Lt. Jim Gordon and DA Harvey Dent.",
        "genres": ["action", "crime", "drama"],
        "keywords": ["joker", "batman", "superhero", "gotham", "villain"],
        "cast": ["ChristianBale", "HeathLedger", "AaronEckhart"],
        "director": "ChristopherNolan",
        "vote_average": 9.0, "popularity": 123.0,
    },
    {
        "title": "Inception",
        "overview": "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea.",
        "genres": ["action", "adventure", "scifi"],
        "keywords": ["dream", "heist", "subconscious", "mindbending", "reality"],
        "cast": ["LeonardoDiCaprio", "JosephGordonLevitt", "EllenPage"],
        "director": "ChristopherNolan",
        "vote_average": 8.8, "popularity": 112.0,
    },
    {
        "title": "Interstellar",
        "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "genres": ["adventure", "drama", "scifi"],
        "keywords": ["space", "wormhole", "time", "gravity", "future"],
        "cast": ["MatthewMcConaughey", "AnnHathaway", "JessicaChastain"],
        "director": "ChristopherNolan",
        "vote_average": 8.6, "popularity": 98.0,
    },
    {
        "title": "The Matrix",
        "overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.",
        "genres": ["action", "scifi"],
        "keywords": ["virtualreality", "hacker", "dystopia", "rebellion", "simulation"],
        "cast": ["KeanuReeves", "LaurenceFishburne", "CarrieAnneMoss"],
        "director": "LanaWachowski",
        "vote_average": 8.7, "popularity": 105.0,
    },
    {
        "title": "Pulp Fiction",
        "overview": "The lives of two mob hitmen, a boxer, a gangster and his wife intertwine in four tales of violence and redemption.",
        "genres": ["crime", "drama", "thriller"],
        "keywords": ["nonlinear", "hitman", "gangster", "violence", "redemption"],
        "cast": ["JohnTravolta", "SamuelLJackson", "UmaThurman"],
        "director": "QuentinTarantino",
        "vote_average": 8.9, "popularity": 89.0,
    },
    {
        "title": "The Shawshank Redemption",
        "overview": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.",
        "genres": ["drama"],
        "keywords": ["prison", "friendship", "hope", "redemption", "freedom"],
        "cast": ["TimRobbins", "MorganFreeman", "BobGunton"],
        "director": "FrankDarabont",
        "vote_average": 9.3, "popularity": 76.0,
    },
    {
        "title": "Fight Club",
        "overview": "An insomniac office worker and a devil-may-care soapmaker form an underground fight club.",
        "genres": ["drama", "thriller"],
        "keywords": ["identity", "consumerism", "anarchy", "violence", "psychology"],
        "cast": ["BradPitt", "EdwardNorton", "HelenaBohamCarter"],
        "director": "DavidFincher",
        "vote_average": 8.8, "popularity": 95.0,
    },
    {
        "title": "Forrest Gump",
        "overview": "The presidencies of Kennedy and Johnson, Vietnam, Watergate, and other historical events unfold through the perspective of an Alabama man.",
        "genres": ["drama", "romance"],
        "keywords": ["history", "love", "running", "destiny", "innocence"],
        "cast": ["TomHanks", "RobinWright", "GarySimese"],
        "director": "RobertZemeckis",
        "vote_average": 8.8, "popularity": 86.0,
    },
    {
        "title": "Goodfellas",
        "overview": "The story of Henry Hill and his life in the mob, covering his relationship with his wife Karen Hill and his mob partners.",
        "genres": ["crime", "drama"],
        "keywords": ["mafia", "gangster", "crime", "betrayal", "loyalty"],
        "cast": ["RayLiotta", "RobertDeNiro", "JoePesci"],
        "director": "MartinScorsese",
        "vote_average": 8.7, "popularity": 88.0,
    },
    {
        "title": "The Silence of the Lambs",
        "overview": "A young FBI cadet must receive the help of an incarcerated and manipulative cannibal killer to catch another serial killer.",
        "genres": ["crime", "drama", "thriller"],
        "keywords": ["serialkiller", "fbi", "psychological", "murder", "manipulation"],
        "cast": ["JodieFoster", "AnthonyHopkins", "ScottGlenn"],
        "director": "JonathanDemme",
        "vote_average": 8.6, "popularity": 80.0,
    },
    {
        "title": "Se7en",
        "overview": "Two detectives track a serial killer who uses the seven deadly sins as his motives.",
        "genres": ["crime", "drama", "mystery"],
        "keywords": ["serialkiller", "detective", "sins", "dark", "mystery"],
        "cast": ["BradPitt", "MorganFreeman", "KevinSpacey"],
        "director": "DavidFincher",
        "vote_average": 8.6, "popularity": 83.0,
    },
    {
        "title": "The Avengers",
        "overview": "Earth's mightiest heroes must come together to stop Loki and his alien army from enslaving humanity.",
        "genres": ["action", "adventure", "scifi"],
        "keywords": ["superhero", "marvel", "teamwork", "alien", "avengers"],
        "cast": ["RobertDowneyJr", "ChrisEvans", "ChrisHemsworth"],
        "director": "JossWhedon",
        "vote_average": 8.0, "popularity": 140.0,
    },
    {
        "title": "Iron Man",
        "overview": "After being held captive in an Afghan cave, billionaire engineer Tony Stark creates a unique weaponized suit of armor to fight evil.",
        "genres": ["action", "adventure", "scifi"],
        "keywords": ["superhero", "marvel", "ironman", "billionaire", "armor"],
        "cast": ["RobertDowneyJr", "TerencHoward", "JeffBridges"],
        "director": "JonFavreau",
        "vote_average": 7.9, "popularity": 135.0,
    },
    {
        "title": "Schindler's List",
        "overview": "In German-occupied Poland during World War II, industrialist Oskar Schindler gradually becomes concerned for his Jewish workforce.",
        "genres": ["biography", "drama", "history"],
        "keywords": ["holocaust", "wwii", "rescue", "humanitarianism", "survival"],
        "cast": ["LiamNeeson", "BenKingsley", "RalphFiennes"],
        "director": "StevenSpielberg",
        "vote_average": 9.0, "popularity": 72.0,
    },
    {
        "title": "The Lord of the Rings: The Fellowship of the Ring",
        "overview": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring.",
        "genres": ["adventure", "drama", "fantasy"],
        "keywords": ["ring", "quest", "fantasy", "hobbit", "middleearth"],
        "cast": ["ElijahWood", "IanMcKellen", "OrlandoBloom"],
        "director": "PeterJackson",
        "vote_average": 8.8, "popularity": 115.0,
    },
    {
        "title": "The Lord of the Rings: The Two Towers",
        "overview": "While Frodo and Sam edge closer to Mordor with the help of the creature Gollum, the divided fellowship makes a stand at Helm's Deep.",
        "genres": ["adventure", "drama", "fantasy"],
        "keywords": ["ring", "battle", "fantasy", "hobbit", "war"],
        "cast": ["ElijahWood", "IanMcKellen", "ViggoMortensen"],
        "director": "PeterJackson",
        "vote_average": 8.7, "popularity": 110.0,
    },
    {
        "title": "Avatar",
        "overview": "A paraplegic marine dispatched to the moon Pandora on a unique mission becomes torn between following his orders and protecting the world he feels is his home.",
        "genres": ["action", "adventure", "fantasy"],
        "keywords": ["alien", "nature", "colonialism", "scifi", "pandora"],
        "cast": ["SamWorthington", "ZoeSaldana", "SigourneyWeaver"],
        "director": "JamesCameron",
        "vote_average": 7.8, "popularity": 150.0,
    },
    {
        "title": "Titanic",
        "overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.",
        "genres": ["drama", "romance"],
        "keywords": ["ship", "love", "tragedy", "class", "ocean"],
        "cast": ["LeonardoDiCaprio", "KateWinslet", "BillyZane"],
        "director": "JamesCameron",
        "vote_average": 7.8, "popularity": 118.0,
    },
    {
        "title": "Jurassic Park",
        "overview": "During a preview tour, a theme park suffers a major power breakdown that allows its cloned dinosaur exhibits to run amok.",
        "genres": ["adventure", "scifi", "thriller"],
        "keywords": ["dinosaurs", "dna", "island", "science", "escape"],
        "cast": ["SamNeill", "LauraDearn", "JeffGoldblum"],
        "director": "StevenSpielberg",
        "vote_average": 8.2, "popularity": 92.0,
    },
    {
        "title": "The Lion King",
        "overview": "Lion prince Simba and his father are targeted by his bitter uncle, who wants to ascend the throne himself.",
        "genres": ["animation", "adventure", "drama"],
        "keywords": ["lion", "africa", "royalty", "betrayal", "identity"],
        "cast": ["MatthewBroderick", "JeremyIrons", "JamearlJones"],
        "director": "RogerAllers",
        "vote_average": 8.5, "popularity": 96.0,
    },
]


def _generate_demo_dataset() -> pd.DataFrame:
    df = pd.DataFrame(_DEMO_MOVIES)
    df["release_date"] = "2000-01-01"
    df["runtime"]      = 120
    return df
