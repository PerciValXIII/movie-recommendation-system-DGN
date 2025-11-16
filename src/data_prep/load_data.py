import os
import pandas as pd


def load_movielens_data(raw_dir: str = "data/raw/"):
    """
    Load the core MovieLens CSVs from disk.

    Parameters
    ----------
    raw_dir : str
        Path to the folder containing the raw MovieLens CSVs:
        - ratings.csv with columns [userId, movieId, rating, timestamp]
        - movies.csv with columns [movieId, title, genres]

    Returns
    -------
    ratings : pd.DataFrame
        User-movie interactions (explicit ratings).
    movies : pd.DataFrame
        Movie metadata (title, genres, etc.).
    """

    ratings_path = os.path.join(raw_dir, "rating.csv")
    movies_path = os.path.join(raw_dir, "movie.csv")

    # Read CSVs
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    # ---- Basic sanity checks to fail fast if data isn't correct ----
    expected_ratings_cols = {"userId", "movieId", "rating", "timestamp"}
    expected_movies_cols = {"movieId", "title", "genres"}

    if not expected_ratings_cols.issubset(ratings.columns):
        missing = expected_ratings_cols.difference(ratings.columns)
        raise ValueError(f"ratings.csv missing columns: {missing}")

    if not expected_movies_cols.issubset(movies.columns):
        missing = expected_movies_cols.difference(movies.columns)
        raise ValueError(f"movies.csv missing columns: {missing}")
    
    # --------- snaity check done ---------

    return ratings, movies
