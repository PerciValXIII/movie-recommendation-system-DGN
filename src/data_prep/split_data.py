import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


def _split_user_interactions(
    df_user: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
):
    """
    Given all ratings for ONE user (already filtered and sorted by timestamp),
    break them into train/val/test by time.

    Returns three DataFrames: train_df, val_df, test_df.
    Some of these can be empty if the user doesn't have enough ratings.
    """

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "splits must sum to 1"

    n = len(df_user)
    if n == 0:
        return (
            df_user.iloc[0:0].copy(),
            df_user.iloc[0:0].copy(),
            df_user.iloc[0:0].copy(),
        )

    # indices for split boundaries
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df_user.iloc[:train_end].copy()
    val_df = df_user.iloc[train_end:val_end].copy()
    test_df = df_user.iloc[val_end:].copy()

    # If user is tiny (like 3 ratings total), val/test may end up empty. That's fine.
    return train_df, val_df, test_df


def _generate_negative_samples_for_split(
    pos_df: pd.DataFrame,
    all_user_hist: Dict[int, set],
    all_movie_ids: np.ndarray,
    num_neg_per_pos: float = 1.0,
    seed: int = 42,
):
    """
    For a given split (train/val/test), we have a set of positive pairs
    (user_idx, movie_idx). We generate negative pairs by pairing each user
    with movies they have NOT interacted with.

    We try to keep roughly `num_neg_per_pos` negatives per positive.

    Returns
    -------
    neg_df : pd.DataFrame with columns:
        user_idx, movie_idx, label (=0)
    """

    rng = np.random.default_rng(seed)

    neg_rows = []

    # We'll group positives by user to be efficient.
    grouped = pos_df.groupby("user_idx")["movie_idx"].apply(list)

    for user_idx, pos_movies_for_user in grouped.items():
        already_seen = all_user_hist[user_idx]  # set of movie_idx
        num_pos = len(pos_movies_for_user)
        num_neg = int(num_pos * num_neg_per_pos)

        # sample candidates the user has NOT seen
        # we sample with replacement if needed to avoid edge cases
        available_movies = np.setdiff1d(all_movie_ids, np.array(list(already_seen)))

        if len(available_movies) == 0:
            # weird edge case: user has seen literally all movies in this subset
            continue

        if num_neg > len(available_movies):
            sampled_neg_movies = rng.choice(available_movies, size=num_neg, replace=True)
        else:
            sampled_neg_movies = rng.choice(available_movies, size=num_neg, replace=False)

        for m in sampled_neg_movies:
            neg_rows.append(
                {
                    "user_idx": user_idx,
                    "movie_idx": int(m),
                    "label": 0,
                }
            )

    if len(neg_rows) == 0:
        neg_df = pd.DataFrame(columns=["user_idx", "movie_idx", "label"])
    else:
        neg_df = pd.DataFrame(neg_rows)

    return neg_df


def make_splits(
    ratings_path: str = "data/processed/ratings.csv",
    out_dir: str = "data/processed/",
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    min_interactions_required: int = 5,
    num_neg_per_pos: float = 1.0,
):
    """
    Main driver for creating train/val/test splits + negative samples.

    Steps:
    1. Load processed ratings (already has user_idx, movie_idx).
    2. Sort each user's interactions by timestamp.
    3. Split by time into train/val/test.
    4. Build per-user interaction history set (for negative sampling).
    5. For each split, generate negatives.
    6. Save all CSVs to disk.

    Output CSV columns:
      * *_pos.csv: user_idx, movie_idx, rating, timestamp, label=1
      * *_neg.csv: user_idx, movie_idx, label=0
    """

    os.makedirs(out_dir, exist_ok=True)

    ratings = pd.read_csv(ratings_path)

    # safety check
    expected_cols = {"user_idx", "movie_idx", "rating", "timestamp"}
    if not expected_cols.issubset(ratings.columns):
        raise ValueError(f"ratings.csv missing columns {expected_cols - set(ratings.columns)}")

    # Sort by timestamp within each user
    ratings_sorted = ratings.sort_values(["user_idx", "timestamp"]).reset_index(drop=True)

    all_users = ratings_sorted["user_idx"].unique()
    all_movies = ratings_sorted["movie_idx"].unique()

    train_parts = []
    val_parts = []
    test_parts = []

    # We'll also build a dict of full user histories (all movies they've interacted with),
    # for later negative sampling.
    user_history = {int(u): set() for u in all_users}

    # We'll populate user_history first using ALL interactions (full timeline).
    for row in ratings_sorted.itertuples(index=False):
        user_history[int(row.user_idx)].add(int(row.movie_idx))

    # Now, for each user, split their rows into train/val/test based on timestamp order.
    for u in all_users:
        df_user = ratings_sorted[ratings_sorted["user_idx"] == u]

        # skip very cold users
        if len(df_user) < min_interactions_required:
            # Put ALL of them into train (model at least learns embedding),
            # and nothing into val/test for this user.
            df_user_train = df_user.copy()
            df_user_val = df_user.iloc[0:0].copy()
            df_user_test = df_user.iloc[0:0].copy()
        else:
            df_user_train, df_user_val, df_user_test = _split_user_interactions(
                df_user,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )

        train_parts.append(df_user_train)
        val_parts.append(df_user_val)
        test_parts.append(df_user_test)

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # Add label=1 on positives
    train_pos = train_df.copy()
    train_pos["label"] = 1

    val_pos = val_df.copy()
    val_pos["label"] = 1

    test_pos = test_df.copy()
    test_pos["label"] = 1

    # Generate negatives for each split
    all_movie_ids = np.array(all_movies)

    train_neg = _generate_negative_samples_for_split(
        train_pos, user_history, all_movie_ids, num_neg_per_pos=num_neg_per_pos, seed=42
    )
    val_neg = _generate_negative_samples_for_split(
        val_pos, user_history, all_movie_ids, num_neg_per_pos=num_neg_per_pos, seed=123
    )
    test_neg = _generate_negative_samples_for_split(
        test_pos, user_history, all_movie_ids, num_neg_per_pos=num_neg_per_pos, seed=999
    )

    # Reorder / keep consistent columns for saving
    cols_pos = ["user_idx", "movie_idx", "rating", "timestamp", "label"]
    cols_neg = ["user_idx", "movie_idx", "label"]

    train_pos = train_pos[cols_pos]
    val_pos = val_pos[cols_pos]
    test_pos = test_pos[cols_pos]

    train_neg = train_neg[cols_neg]
    val_neg = val_neg[cols_neg]
    test_neg = test_neg[cols_neg]

    # Save all six CSVs
    train_pos.to_csv(os.path.join(out_dir, "train_pos.csv"), index=False)
    train_neg.to_csv(os.path.join(out_dir, "train_neg.csv"), index=False)

    val_pos.to_csv(os.path.join(out_dir, "val_pos.csv"), index=False)
    val_neg.to_csv(os.path.join(out_dir, "val_neg.csv"), index=False)

    test_pos.to_csv(os.path.join(out_dir, "test_pos.csv"), index=False)
    test_neg.to_csv(os.path.join(out_dir, "test_neg.csv"), index=False)

    print("✅ Data split complete.")
    print(f"Train: {len(train_pos)} pos / {len(train_neg)} neg")
    print(f"Val:   {len(val_pos)} pos / {len(val_neg)} neg")
    print(f"Test:  {len(test_pos)} pos / {len(test_neg)} neg")

    return {
        "train_pos": train_pos,
        "train_neg": train_neg,
        "val_pos": val_pos,
        "val_neg": val_neg,
        "test_pos": test_pos,
        "test_neg": test_neg,
    }
