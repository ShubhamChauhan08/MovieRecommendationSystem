## Setup
1. Clone the repo
```bash
   git clone https://github.com/YOUR_USERNAME/movie-recommender.git
   cd movie-recommender
```
2. Install dependencies
```bash
   pip install -r requirements.txt
```
3. Download TMDB data from https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
   and place both CSVs in the `data/` folder.

4. Build the cache
```bash
   python src/train.py
```
5. Optional: enable movie poster previews
```bash
   set OMDB_API_KEY=your_free_omdb_key
```
Get a free key from https://www.omdbapi.com/apikey.aspx. Without this key, the app still shows polished fallback movie tiles.

6. Run the app
```bash
   python -m streamlit run src/app.py
```
