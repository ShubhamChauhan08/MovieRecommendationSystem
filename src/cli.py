"""
cli.py — Command-line interface for quick recommendations.

Usage
-----
    python cli.py "Inception"
    python cli.py "The Dark Knight" --top-n 10
    python cli.py --retrain
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from config import TOP_N
from recommender import MovieNotFoundError, get_recommendations
from train import train

logging.basicConfig(
    level=logging.WARNING,           # silence info logs in CLI mode
    format="%(levelname)s  %(message)s",
)


def main():
    parser = argparse.ArgumentParser(
        description="Movie Recommendation System — CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py "Inception"
  python cli.py "The Dark Knight" --top-n 10
  python cli.py --retrain
        """,
    )
    parser.add_argument("title", nargs="?", help="Movie title to query")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="Number of results")
    parser.add_argument("--retrain", action="store_true", help="Force re-training")
    args = parser.parse_args()

    movies_df, tfidf_matrix, _ = train(force=args.retrain)

    if not args.title:
        print("No title provided. Use: python cli.py \"Movie Title\"")
        sys.exit(0)

    try:
        results = get_recommendations(args.title, movies_df, tfidf_matrix, top_n=args.top_n)
    except MovieNotFoundError as e:
        print(f"\n❌  {e}\n")
        sys.exit(1)

    if results.empty:
        print("No recommendations found.")
        sys.exit(0)

    print(f"\n🎬  Top {len(results)} recommendations for '{args.title}'\n")
    print("─" * 70)
    for _, row in results.iterrows():
        print(f"  #{int(row['rank'])}  {row['title']}")
        print(f"      Similarity: {row['similarity_score']:.4f}  |  "
              f"Rating: {row.get('vote_average', 'N/A')}/10")
        genres = row.get('genres', '')
        if genres:
            print(f"      Genres: {genres}")
        overview = row.get('overview', '')
        if overview:
            print(f"      {overview[:120]}…" if len(overview) > 120 else f"      {overview}")
        print()


if __name__ == "__main__":
    main()
