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
5. Run the app
```bash
   python -m streamlit run src/app.py
```