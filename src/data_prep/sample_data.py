import os
import random
import pandas as pd


def sample_users(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n_users: int = 10000,
    min_ratings_per_user: int = 20,
    out_dir: str = "data/processed/"
):
    """
    Create a smaller, consistent MovieLens slice by selecting a subset of users
    and keeping all their ratings + corresponding movies.

    Parameters
    ----------
    ratings : pd.DataFrame
        Raw ratings data with columns [userId, movieId, rating, timestamp].
    movies : pd.DataFrame
        Raw movies data with columns [movieId, title, genres].
    n_users : int, default=5000
        Number of distinct users to include.
    min_ratings_per_user : int, default=20
        Ensure sampled users have at least this many ratings.
    out_dir : str
        Directory to save the sampled CSVs.

    Returns
    -------
    ratings_sampled, movies_sampled : pd.DataFrame
        Filtered subsets ready for preprocessing.
    """

    # 1. Filter out users with too few ratings first
    user_counts = ratings["userId"].value_counts()
    eligible_users = user_counts[user_counts >= min_ratings_per_user].index.tolist()

    if len(eligible_users) < n_users:
        raise ValueError(
            f"Only {len(eligible_users)} users meet the minimum ratings threshold."
        )

    # 2. Randomly select N users from the eligible set
    sampled_users = random.sample(eligible_users, n_users)
    ratings_sampled = ratings[ratings["userId"].isin(sampled_users)].copy()

    # 3. Keep only movies that appear in this subset
    sampled_movie_ids = ratings_sampled["movieId"].unique().tolist()
    movies_sampled = movies[movies["movieId"].isin(sampled_movie_ids)].copy()

    # 4. Create output directory and save
    os.makedirs(out_dir, exist_ok=True)
    ratings_out = os.path.join(out_dir, "ratings_sampled_raw.csv")
    movies_out = os.path.join(out_dir, "movies_sampled_raw.csv")

    ratings_sampled.to_csv(ratings_out, index=False)
    movies_sampled.to_csv(movies_out, index=False)

    print(
        f"✅ Sampled {len(sampled_users)} users, "
        f"{len(sampled_movie_ids)} movies, "
        f"{len(ratings_sampled)} ratings."
    )
    print(f"Saved to: {ratings_out} and {movies_out}")

    return ratings_sampled, movies_sampled
