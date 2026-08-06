"""
app.py — Moodflicks Mood-Based Movie Recommender
Launch: python -m streamlit run src/app.py
"""
import html
import json
import os, sys
import urllib.parse
import urllib.request
import streamlit as st

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from train import train
from mood_recommender import (
    MOOD_MAP, GENRE_OPTIONS, ERA_MAP,
    recommend_by_mood, recommend_by_vibe, recommend_by_taste,
)

st.set_page_config(page_title="MoodFlicks · What are you in the mood for?",
                   page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&family=DM+Mono:wght@400;500&display=swap');

*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
  background:#07080f!important;color:#e2ddd6;font-family:'DM Sans',sans-serif}
[data-testid="stAppViewContainer"]::before{
  content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background:
    radial-gradient(ellipse 70% 50% at 10% 0%,rgba(99,102,241,.07) 0%,transparent 55%),
    radial-gradient(ellipse 50% 40% at 90% 90%,rgba(236,72,153,.05) 0%,transparent 55%)}
#MainMenu,footer,header,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"]{display:none!important}
.block-container{padding:0!important;max-width:100%!important}

/* ── NAV ── */
.top-nav{display:flex;align-items:center;justify-content:space-between;
  padding:18px 56px;border-bottom:1px solid rgba(255,255,255,.06);position:relative;z-index:10}
.nav-logo{font-family:'Syne',sans-serif;font-size:22px;font-weight:800;
  letter-spacing:-.02em;color:#fff}
.nav-logo span{color:#6366f1}
.nav-tagline{font-family:'DM Mono',monospace;font-size:10px;letter-spacing:.25em;
  color:#4b5563;text-transform:uppercase}

/* ── HERO ── */
.hero{padding:64px 56px 48px;position:relative;z-index:1}
.hero-q{font-family:'Syne',sans-serif;font-size:clamp(36px,5.5vw,72px);
  font-weight:800;line-height:1.05;color:#f0ede8;letter-spacing:-.03em;margin-bottom:16px}
.hero-q em{color:#6366f1;font-style:normal}
.hero-sub{font-size:15px;color:#6b7280;max-width:520px;line-height:1.6}

/* ── MODE TABS ── */
.mode-row{display:flex;gap:2px;padding:0 56px 0;margin-bottom:48px;position:relative;z-index:1}
.mode-tab{
  flex:1;padding:16px 20px;text-align:center;cursor:pointer;
  border:1px solid rgba(255,255,255,.06);border-radius:6px;
  font-family:'Syne',sans-serif;font-size:14px;font-weight:600;
  color:#6b7280;background:rgba(255,255,255,.02);
  transition:all .2s ease}
.mode-tab:hover{border-color:rgba(99,102,241,.3);color:#a5b4fc;background:rgba(99,102,241,.05)}
.mode-tab.active{border-color:#6366f1;color:#fff;background:rgba(99,102,241,.12)}
.mode-tab .tab-icon{font-size:22px;display:block;margin-bottom:4px}

/* ── SECTION ── */
.section{padding:0 56px 48px;position:relative;z-index:1}
.section-title{font-family:'Syne',sans-serif;font-size:13px;font-weight:700;
  letter-spacing:.2em;text-transform:uppercase;color:#4b5563;margin-bottom:20px;
  display:flex;align-items:center;gap:10px}
.section-title::after{content:'';flex:1;height:1px;background:rgba(255,255,255,.06)}

/* ── MOOD GRID ── */
.mood-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:32px}
.mood-card{
  padding:18px 14px;border-radius:8px;cursor:pointer;text-align:center;
  border:2px solid rgba(255,255,255,.06);background:rgba(255,255,255,.02);
  transition:all .2s ease;position:relative;overflow:hidden}
.mood-card::before{content:'';position:absolute;inset:0;opacity:0;
  transition:opacity .2s;border-radius:6px}
.mood-card:hover::before,.mood-card.sel::before{opacity:1}
.mood-card:hover,.mood-card.sel{transform:translateY(-2px)}
.mood-emoji{font-size:28px;display:block;margin-bottom:8px;position:relative;z-index:1}
.mood-label{font-family:'Syne',sans-serif;font-size:12px;font-weight:700;
  color:#e2ddd6;position:relative;z-index:1;line-height:1.3}
.mood-desc{font-size:10px;color:#6b7280;margin-top:4px;position:relative;z-index:1;line-height:1.4}

/* ── GENRE CHIPS ── */
.genre-grid{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:28px}
.genre-chip{
  padding:8px 18px;border-radius:999px;cursor:pointer;
  font-family:'DM Sans',sans-serif;font-size:13px;font-weight:500;
  border:1px solid rgba(255,255,255,.1);color:#9ca3af;background:transparent;
  transition:all .15s ease}
.genre-chip:hover{border-color:#6366f1;color:#a5b4fc;background:rgba(99,102,241,.08)}
.genre-chip.sel{border-color:#6366f1;color:#fff;background:rgba(99,102,241,.2)}

/* ── FILTER ROW ── */
.filter-row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:32px}

/* ── BIG BUTTON ── */
[data-testid="stButton"] button{
  background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
  color:white!important;border:none!important;border-radius:8px!important;
  font-family:'Syne',sans-serif!important;font-size:16px!important;font-weight:700!important;
  letter-spacing:.04em!important;padding:16px 40px!important;
  height:auto!important;width:100%!important;transition:all .2s ease!important;
  text-transform:uppercase!important}
[data-testid="stButton"] button:hover{
  background:linear-gradient(135deg,#4f46e5,#7c3aed)!important;
  transform:translateY(-2px)!important;
  box-shadow:0 12px 40px rgba(99,102,241,.4)!important}

/* ── STREAMLIT WIDGETS ── */
[data-testid="stSelectbox"]>div>div,[data-testid="stMultiSelect"]>div>div{
  background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.1)!important;
  border-radius:6px!important;color:#e2ddd6!important}
[data-testid="stSelectbox"] label,[data-testid="stMultiSelect"] label{
  font-family:'DM Mono',monospace!important;font-size:11px!important;
  letter-spacing:.15em!important;text-transform:uppercase!important;color:#6b7280!important}
[data-testid="stSlider"]>div>div>div>div{background:#6366f1!important}
[data-testid="stSlider"] label{font-family:'DM Mono',monospace!important;
  font-size:11px!important;letter-spacing:.15em!important;text-transform:uppercase!important;color:#6b7280!important}
[data-testid="stRadio"] label{color:#9ca3af!important;font-size:13px!important}
[data-testid="stRadio"]>div>label:has(input:checked){color:#a5b4fc!important}

/* ── RESULTS ── */
.results-section{padding:0 56px 80px;position:relative;z-index:1}
.results-header{margin-bottom:28px}
.results-label{font-family:'DM Mono',monospace;font-size:10px;letter-spacing:.3em;
  color:#6366f1;text-transform:uppercase;margin-bottom:6px}
.results-headline{font-family:'Syne',sans-serif;font-size:32px;font-weight:800;
  color:#f0ede8;letter-spacing:-.02em}
.results-count{font-size:13px;color:#6b7280;margin-top:4px}

/* ── MOVIE CARD ── */
.movie-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.m-card{
  display:grid;grid-template-columns:108px minmax(0,1fr);gap:18px;
  min-height:196px;padding:14px;border-radius:10px;
  background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.06);
  transition:all .2s ease;animation:fadeUp .4s ease both;position:relative;overflow:hidden}
.m-card::before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;
  background:linear-gradient(180deg,#6366f1,#8b5cf6);opacity:0;transition:opacity .2s}
.m-card:hover{background:rgba(99,102,241,.06);border-color:rgba(99,102,241,.2);transform:translateY(-2px)}
.m-card:hover::before{opacity:1}

@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
.m-card:nth-child(1){animation-delay:.04s}.m-card:nth-child(2){animation-delay:.08s}
.m-card:nth-child(3){animation-delay:.12s}.m-card:nth-child(4){animation-delay:.16s}
.m-card:nth-child(5){animation-delay:.20s}.m-card:nth-child(6){animation-delay:.24s}
.m-card:nth-child(7){animation-delay:.28s}.m-card:nth-child(8){animation-delay:.32s}
.m-card:nth-child(9){animation-delay:.36s}.m-card:nth-child(10){animation-delay:.40s}

.m-poster{
  width:108px;aspect-ratio:2/3;border-radius:8px;overflow:hidden;position:relative;
  background:linear-gradient(145deg,rgba(99,102,241,.22),rgba(236,72,153,.14) 55%,rgba(255,255,255,.05));
  border:1px solid rgba(255,255,255,.08);box-shadow:0 16px 42px rgba(0,0,0,.22)}
.m-poster img{width:100%;height:100%;object-fit:cover;display:block}
.m-poster-fallback{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
  padding:12px;text-align:center}
.m-poster-mark{font-family:'Syne',sans-serif;font-size:38px;font-weight:800;color:#f0ede8;line-height:1}
.m-poster-line{width:34px;height:3px;margin:12px 0 8px;border-radius:999px;background:#818cf8}
.m-poster-label{font-family:'DM Mono',monospace;font-size:8px;letter-spacing:.18em;color:#a5b4fc;text-transform:uppercase}
.m-body{min-width:0}
.m-top{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px}
.m-title{font-family:'Syne',sans-serif;font-size:17px;font-weight:700;
  color:#f0ede8;line-height:1.2;flex:1;padding-right:12px}
.m-scores{display:flex;flex-direction:column;align-items:flex-end;gap:4px;flex-shrink:0}
.m-rating{font-family:'Syne',sans-serif;font-size:20px;font-weight:800;color:#f0ede8}
.m-rating span{font-size:11px;color:#6b7280;font-family:'DM Mono',monospace}
.m-match{font-family:'DM Mono',monospace;font-size:10px;color:#818cf8;letter-spacing:.05em}
.m-tags{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:10px}
.m-tag{font-family:'DM Mono',monospace;font-size:9px;letter-spacing:.08em;text-transform:uppercase;
  padding:2px 8px;border-radius:3px;background:rgba(99,102,241,.1);
  color:#818cf8;border:1px solid rgba(99,102,241,.2)}
.m-tag-yr{background:rgba(255,255,255,.05);color:#6b7280;border-color:rgba(255,255,255,.08)}
.m-overview{font-size:12px;color:#4b5563;line-height:1.6;
  display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.m-card:hover .m-overview{color:#6b7280}
.m-meta{margin-top:10px;font-size:11px;color:#374151;font-family:'DM Mono',monospace;
  display:flex;gap:12px;flex-wrap:wrap}
.m-meta-item{display:flex;align-items:center;gap:4px}

/* ── MATCH BAR ── */
.match-bar-wrap{margin-top:10px}
.match-bar-bg{height:3px;background:rgba(255,255,255,.06);border-radius:2px}
.match-bar-fill{height:3px;border-radius:2px;background:linear-gradient(90deg,#6366f1,#8b5cf6)}

@media (max-width:900px){
  .movie-grid{grid-template-columns:1fr}
}
@media (max-width:560px){
  .m-card{grid-template-columns:82px minmax(0,1fr);gap:12px;padding:12px;min-height:154px}
  .m-poster{width:82px}
  .m-title{font-size:15px}
  .m-rating{font-size:17px}
  .m-overview{-webkit-line-clamp:2}
}

/* ── EMPTY ── */
.empty-hero{padding:64px 56px;text-align:center;position:relative;z-index:1}
.empty-icon{font-size:64px;margin-bottom:16px}
.empty-title{font-family:'Syne',sans-serif;font-size:28px;font-weight:800;color:#f0ede8;margin-bottom:8px}
.empty-sub{font-size:14px;color:#6b7280;max-width:400px;margin:0 auto}

::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:#07080f}
::-webkit-scrollbar-thumb{background:#6366f1;border-radius:2px}
</style>
""", unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading movie database…")
def load_model():
    return train(force=False)

movies_df = load_model()
n_movies = len(movies_df)


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def fetch_movie_poster(title: str, year: str = "") -> str:
    """Return an OMDb poster URL when OMDB_API_KEY is configured."""
    api_key = os.getenv("OMDB_API_KEY", "").strip()
    if not api_key or not title:
        return ""

    params = {"apikey": api_key, "t": title}
    if year and year != "N/A":
        params["y"] = year

    url = "https://www.omdbapi.com/?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        return ""

    poster = data.get("Poster", "")
    return poster if poster and poster != "N/A" else ""

# ── Session state ──────────────────────────────────────────────────────────────
if "mode"         not in st.session_state: st.session_state.mode         = "mood"
if "sel_mood"     not in st.session_state: st.session_state.sel_mood     = None
if "sel_genres"   not in st.session_state: st.session_state.sel_genres   = []
if "results"      not in st.session_state: st.session_state.results      = None
if "result_label" not in st.session_state: st.session_state.result_label = ""

# ── Nav ────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="top-nav">
  <div class="nav-logo">Mood<span>Flicks</span></div>
  <div class="nav-tagline">{n_movies:,} films · AI mood matching</div>
</div>""", unsafe_allow_html=True)

# ── Hero ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-q">What are you in the<br><em>mood</em> for tonight?</div>
  <div class="hero-sub">Tell us how you feel or what you're craving — we'll find the perfect films for you.</div>
</div>""", unsafe_allow_html=True)

# ── Mode selector ──────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🎭  By Mood\nHow are you feeling?", use_container_width=True):
        st.session_state.mode = "mood"; st.session_state.results = None
with col2:
    if st.button("🎬  By Genre\nWhat do you want to watch?", use_container_width=True):
        st.session_state.mode = "vibe"; st.session_state.results = None
with col3:
    if st.button("✨  Taste Quiz\nPersonalise for me", use_container_width=True):
        st.session_state.mode = "quiz"; st.session_state.results = None

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# MODE: MOOD
# ──────────────────────────────────────────────────────────────────────────────
if st.session_state.mode == "mood":
    st.markdown('<div class="section"><div class="section-title">Pick your mood</div></div>',
                unsafe_allow_html=True)

    moods = list(MOOD_MAP.keys())
    cols  = st.columns(5)
    for i, mood in enumerate(moods):
        cfg = MOOD_MAP[mood]
        with cols[i % 5]:
            label = mood.split(" ", 1)
            emoji = label[0]
            name  = label[1] if len(label) > 1 else mood
            is_sel = st.session_state.sel_mood == mood
            border = f"2px solid {cfg['color']}" if is_sel else "2px solid rgba(255,255,255,.06)"
            bg     = "rgba(99,102,241,.08)" if is_sel else "rgba(255,255,255,.02)"
            st.markdown(f"""
            <div class="mood-card" style="border:{border};background:{bg}">
              <span class="mood-emoji">{emoji}</span>
              <div class="mood-label">{name}</div>
              <div class="mood-desc">{cfg['desc']}</div>
            </div>""", unsafe_allow_html=True)
            if st.button("Select", key=f"mood_{i}", use_container_width=True):
                st.session_state.sel_mood = mood
                st.rerun()

    if st.session_state.sel_mood:
        st.markdown("<hr style='border-color:rgba(255,255,255,.06);margin:24px 56px'>",
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            era     = st.selectbox("🗓 Era", list(ERA_MAP.keys()), index=3)
        with c2:
            top_n   = st.slider("🎞 How many films", 5, 20, 10)
        with c3:
            min_r   = st.slider("⭐ Minimum rating", 5.0, 9.0, 7.0, 0.5)

        st.markdown("<div style='padding:0 0 12px'></div>", unsafe_allow_html=True)
        if st.button(f"✦  Find {st.session_state.sel_mood} Movies", use_container_width=True):
            with st.spinner("Curating your list…"):
                res = recommend_by_mood(movies_df, st.session_state.sel_mood,
                                        top_n=top_n, era=era)
                if not res.empty:
                    res = res[res["vote_average"] >= min_r]
                st.session_state.results      = res
                st.session_state.result_label = f"{st.session_state.sel_mood} picks"


# ──────────────────────────────────────────────────────────────────────────────
# MODE: VIBE / GENRE
# ──────────────────────────────────────────────────────────────────────────────
elif st.session_state.mode == "vibe":
    st.markdown('<div class="section"><div class="section-title">Pick genres you want</div></div>',
                unsafe_allow_html=True)

    selected = st.multiselect("Genres (pick as many as you like)",
                              GENRE_OPTIONS,
                              default=st.session_state.sel_genres or [],
                              label_visibility="collapsed")
    st.session_state.sel_genres = selected

    c1, c2, c3, c4 = st.columns(4)
    with c1: era    = st.selectbox("🗓 Era",           list(ERA_MAP.keys()), index=3)
    with c2: min_r  = st.slider("⭐ Min rating",       5.0, 9.0, 7.0, 0.5)
    with c3: top_n  = st.slider("🎞 Films to show",   5, 20, 10)
    with c4: sort_b = st.selectbox("🔢 Sort by",       ["Rating", "Match Score"])

    if st.button("✦  Show Me These Films", use_container_width=True):
        if not selected:
            st.warning("Please pick at least one genre!")
        else:
            with st.spinner("Curating your list…"):
                res = recommend_by_vibe(movies_df, selected,
                                        min_rating=min_r, top_n=top_n,
                                        era=era,
                                        sort_by="rating" if sort_b == "Rating" else "score")
                st.session_state.results      = res
                st.session_state.result_label = " + ".join(selected) + " films"


# ──────────────────────────────────────────────────────────────────────────────
# MODE: TASTE QUIZ
# ──────────────────────────────────────────────────────────────────────────────
elif st.session_state.mode == "quiz":
    st.markdown('<div class="section"><div class="section-title">Tell us your taste</div></div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        liked = st.multiselect("❤️  Genres I love",
                               GENRE_OPTIONS,
                               default=["Action", "Adventure"])
        pace  = st.radio("⚡ Preferred pace",
                         ["Fast-paced", "Slow burn", "Either"], horizontal=True)
    with c2:
        disliked = st.multiselect("🚫  Genres I dislike", GENRE_OPTIONS, default=[])
        length   = st.radio("⏱ Film length",
                            ["Short (<90 min)", "Standard", "Epic (>150 min)", "Any"],
                            index=3, horizontal=True)

    c3, c4 = st.columns(2)
    with c3: min_r  = st.slider("⭐ Minimum rating I'll accept", 5.0, 9.0, 7.0, 0.5)
    with c4: top_n  = st.slider("🎞 How many recommendations",   5, 20, 10)

    if st.button("✦  Build My Personal List", use_container_width=True):
        if not liked:
            st.warning("Please pick at least one genre you love!")
        else:
            with st.spinner("Building your personalised list…"):
                res = recommend_by_taste(movies_df, liked, disliked,
                                         pace=pace, length=length,
                                         min_rating=min_r, top_n=top_n)
                st.session_state.results      = res
                st.session_state.result_label = "Your personalised picks"


# ──────────────────────────────────────────────────────────────────────────────
# RESULTS RENDERER
# ──────────────────────────────────────────────────────────────────────────────
def render_results(results, label: str):
    if results is None:
        st.markdown("""
        <div class="empty-hero">
          <div class="empty-icon">🎬</div>
          <div class="empty-title">Your recommendations will appear here</div>
          <div class="empty-sub">Choose a mood, pick genres, or take the taste quiz above</div>
        </div>""", unsafe_allow_html=True)
        return

    if results.empty:
        st.markdown("""
        <div class="empty-hero">
          <div class="empty-icon">😕</div>
          <div class="empty-title">No matches found</div>
          <div class="empty-sub">Try lowering the minimum rating or choosing a different era</div>
        </div>""", unsafe_allow_html=True)
        return

    def clean_text(value, default=""):
        if hasattr(value, "iloc"):
            value = value.iloc[0] if len(value) else default
        if value is None:
            value = default
        return html.escape(str(value))

    def plain_text(value, default=""):
        if hasattr(value, "iloc"):
            value = value.iloc[0] if len(value) else default
        if value is None:
            value = default
        return str(value)

    count = len(results)
    label = clean_text(label)
    st.markdown(f"""
    <div class="results-section">
      <div class="results-header">
        <div class="results-label">Your recommendations</div>
        <div class="results-headline">{label}</div>
        <div class="results-count">{count} films curated for you</div>
      </div>
    </div>""", unsafe_allow_html=True)

    # Build all cards in one HTML block
    cards = ""
    for i, row in results.iterrows():
        raw_title = plain_text(row.get("title", "Untitled film"), "Untitled film")
        raw_year  = plain_text(row.get("year", ""))
        title    = clean_text(raw_title, "Untitled film")
        genres   = clean_text(row.get("genres", "") or "")
        overview = clean_text(row.get("overview", ""))
        rating   = row.get("vote_average", 0)
        match    = float(row.get("match_score", 0))
        year     = clean_text(raw_year)
        director = clean_text(row.get("director", "") or "")
        runtime  = clean_text(row.get("runtime", "") or "")
        poster_url = clean_text(fetch_movie_poster(raw_title, raw_year))
        poster_alt = f"{title} poster"
        poster = (
            f'<img src="{poster_url}" alt="{poster_alt}" loading="lazy">'
            if poster_url
            else f'''
              <div class="m-poster-fallback">
                <div class="m-poster-mark">{html.escape(raw_title[:1].upper() or "M")}</div>
                <div class="m-poster-line"></div>
                <div class="m-poster-label">Film Pick</div>
              </div>'''
        )

        genre_tags = "".join(
            f'<span class="m-tag">{g.strip()}</span>'
            for g in genres.split(",")[:3] if g.strip()
        )
        yr_tag  = f'<span class="m-tag m-tag-yr">{year}</span>' if year and year != "N/A" else ""
        rt_tag  = f'<span class="m-tag m-tag-yr">{runtime}min</span>' if runtime and runtime != "0" else ""
        bar_w   = min(match, 100)
        dir_txt = f'<div class="m-meta-item">🎬 {director}</div>' if director and director.lower() not in ("","nan") else ""

        cards += f"""
<div class="m-card">
  <div class="m-poster">{poster}</div>
  <div class="m-body">
    <div class="m-top">
      <div class="m-title">{title}</div>
      <div class="m-scores">
        <div class="m-rating">{rating}<span>/10</span></div>
        <div class="m-match">{match:.0f}% match</div>
      </div>
    </div>
    <div class="m-tags">{genre_tags}{yr_tag}{rt_tag}</div>
    <div class="m-overview">{overview[:260]}</div>
    <div class="match-bar-wrap">
      <div class="match-bar-bg"><div class="match-bar-fill" style="width:{bar_w:.1f}%"></div></div>
    </div>
    <div class="m-meta">{dir_txt}</div>
  </div>
</div>"""

    st.markdown(f'<div class="results-section"><div class="movie-grid">{cards}</div></div>',
                unsafe_allow_html=True)


# ── Divider ────────────────────────────────────────────────────────────────────
st.markdown("<hr style='border-color:rgba(255,255,255,.05);margin:8px 56px 32px'>",
            unsafe_allow_html=True)

render_results(st.session_state.results, st.session_state.result_label)
