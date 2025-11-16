import os
import pandas as pd
from typing import Tuple, Dict


def build_id_mappings(ratings: pd.DataFrame, movies: pd.DataFrame) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Create contiguous integer index mappings for users and movies.

    Parameters
    ----------
    ratings : pd.DataFrame
        Must contain 'userId' and 'movieId' columns from MovieLens.

    Returns
    -------
    user2idx : dict[int, int]
        Maps original userId -> 0..num_users-1

    movie2idx : dict[int, int]
        Maps original movieId -> 0..num_movies-1
    """
    unique_users = ratings["userId"].unique()
    unique_movies = movies["movieId"].unique()

    user2idx = {uid: i for i, uid in enumerate(sorted(unique_users))} #mapping with the help of dict and enumerate
    movie2idx = {mid: i for i, mid in enumerate(sorted(unique_movies))}

    return user2idx, movie2idx


def apply_id_mappings(ratings: pd.DataFrame,
                      user2idx: Dict[int, int],
                      movie2idx: Dict[int, int]) -> pd.DataFrame:
    """
    Add mapped `user_idx` and `movie_idx` columns to the ratings table.

    Any row whose userId/movieId is not found in the mapping will raise,
    which protects us from silent data drift.

    Returns
    -------
    ratings_idx : pd.DataFrame
        Columns: user_idx, movie_idx, rating, timestamp
    """
    ratings_idx = ratings.copy()

    ratings_idx["user_idx"] = ratings_idx["userId"].map(user2idx)
    ratings_idx["movie_idx"] = ratings_idx["movieId"].map(movie2idx)

    if ratings_idx["user_idx"].isna().any():
        raise ValueError("Found a rating with userId not in user2idx mapping.")
    if ratings_idx["movie_idx"].isna().any():
        raise ValueError("Found a rating with movieId not in movie2idx mapping.")

    # Keep only what we need downstream
    ratings_idx = ratings_idx[["user_idx", "movie_idx", "rating", "timestamp"]]

    return ratings_idx


def explode_genres(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Turn pipe-separated 'genres' column into multi-hot indicator columns.

    Example:
    'Action|Sci-Fi' -> genre_Action=1, genre_Sci-Fi=1, all else=0

    We return a new DataFrame with movieId, title, genres (original string),
    plus the one-hot columns.
    """
    movies_proc = movies.copy()

    # Split "Action|Adventure|Sci-Fi" into lists
    movies_proc["genre_list"] = movies_proc["genres"].apply(lambda x: x.split("|") if isinstance(x, str) else [])

    # Get full set of unique genres
    all_genres = sorted({g for glist in movies_proc["genre_list"] for g in glist if g != "(no genres listed)"})

    # For each genre, create a binary column
    for g in all_genres:
        col_name = f"genre_{g}"
        movies_proc[col_name] = movies_proc["genre_list"].apply(lambda gl: 1 if g in gl else 0)

    # Drop helper list
    movies_proc = movies_proc.drop(columns=["genre_list"])

    return movies_proc, all_genres


def attach_movie_indices(movies: pd.DataFrame,
                         movie2idx: Dict[int, int]) -> pd.DataFrame:
    """
    Add a `movie_idx` column to the movie metadata table.

    Returns
    -------
    movies_idx : pd.DataFrame
        Contains movie_idx, movieId, title, genres, and genre_* columns.
    """
    movies_idx = movies.copy()
    movies_idx["movie_idx"] = movies_idx["movieId"].map(movie2idx)

    # Some movies in movies.csv might never be rated in ratings.csv.
    # Those won't have movie_idx and can be dropped for training.
    movies_idx = movies_idx.dropna(subset=["movie_idx"]).copy()
    movies_idx["movie_idx"] = movies_idx["movie_idx"].astype(int)

    movies_idx = movies_idx.sort_values("movie_idx").reset_index(drop=True)


    return movies_idx


def save_processed(
    users_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    out_dir: str = "data/processed/"
) -> None:
    """
    Save cleaned / mapped data to disk for reuse by later pipeline steps.
    """
    os.makedirs(out_dir, exist_ok=True)

    users_df.to_csv(os.path.join(out_dir, "users.csv"), index=False)
    movies_df.to_csv(os.path.join(out_dir, "movies.csv"), index=False)
    ratings_df.to_csv(os.path.join(out_dir, "ratings.csv"), index=False)


def preprocess_and_save(ratings_raw: pd.DataFrame,
                        movies_raw: pd.DataFrame,
                        out_dir: str = "data/processed/") -> None:
    """
    Full preprocessing pipeline:
    - build ID mappings
    - map ratings to user_idx/movie_idx
    - build movie genre features
    - build users table
    - save everything
    """

    # 1. Build mappings
    user2idx, movie2idx = build_id_mappings(ratings_raw, movies_raw)

    # 2. Apply mappings to ratings
    ratings_idx = apply_id_mappings(ratings_raw, user2idx, movie2idx)

    # 3. Process movie genres into multi-hot
    movies_genre_expanded, all_genres = explode_genres(movies_raw)

    # 4. Attach movie_idx to the movie table (drop movies with no ratings)
    movies_idx = attach_movie_indices(movies_genre_expanded, movie2idx)

    # 5. Build users table
    #    We just need (original userId, user_idx) for reference later.
    users_df = (
        pd.DataFrame(list(user2idx.items()), columns=["userId", "user_idx"])
        .sort_values("user_idx")
        .reset_index(drop=True)
    )

    # 6. Save everything
    save_processed(users_df, movies_idx, ratings_idx, out_dir=out_dir)

    # (Optional: also save mappings, genres list, etc., if you want reusable artifacts)
    pd.Series(user2idx).to_json(os.path.join(out_dir, "user2idx.json"))
    pd.Series(movie2idx).to_json(os.path.join(out_dir, "movie2idx.json"))
    pd.Series(all_genres).to_json(os.path.join(out_dir, "all_genres.json"))
