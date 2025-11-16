import os
import pandas as pd
import torch
import dgl


def build_graph(
    ratings_path="data/processed/train_pos.csv",
    movies_path="data/processed/movies.csv",
    out_path="data/graphs/train_graph.bin"
):
    """
    Build a DGL heterogeneous bipartite graph:
       user --rates--> movie
    using only TRAIN positive edges to avoid data leakage.

    Node types:
      'user'  (0..num_users-1)
      'movie' (0..num_movies-1)

    Movie node features:
      genre one-hot vectors from movies.csv

    Saves:
      data/graphs/train_graph.bin
    """

    # === Load data ===
    train_pos = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    # --- Sanity: make sure movie_idx is dense and sorted ---
    movies = movies.sort_values("movie_idx").reset_index(drop=True)

    # we expect movie_idx to be 0..num_movies-1 with no gaps
    num_movies = movies["movie_idx"].max() + 1
    assert movies["movie_idx"].nunique() == num_movies, (
        f"movies.csv movie_idx not dense: max={num_movies-1}, "
        f"nunique={movies['movie_idx'].nunique()}"
    )

    # === Filter train_pos to only movies we have metadata for ===
    valid_movie_ids = set(movies["movie_idx"].unique())
    mask = train_pos["movie_idx"].isin(valid_movie_ids)
    dropped = (~mask).sum()
    if dropped > 0:
        print(f"⚠️ Dropping {dropped} train edges with unknown movie_idx.")
    train_pos = train_pos[mask].copy()

    # === Edge lists ===
    src_users = torch.tensor(train_pos["user_idx"].values, dtype=torch.int64)
    dst_movies = torch.tensor(train_pos["movie_idx"].values, dtype=torch.int64)

    # users can just be inferred from train_pos
    num_users = train_pos["user_idx"].max() + 1

    # === Build heterograph ===
    g = dgl.heterograph(
        {("user", "rates", "movie"): (src_users, dst_movies)},
        num_nodes_dict={
            "user": num_users,
            "movie": num_movies,
        }
    )

    # === Add movie genre features ===
    genre_cols = [c for c in movies.columns if c.startswith("genre_")]
    movie_feats = torch.tensor(movies[genre_cols].values, dtype=torch.float32)

    # At this point len(movie_feats) MUST equal num_movies
    assert movie_feats.shape[0] == num_movies, (
        f"Feature rows ({movie_feats.shape[0]}) != num_movies ({num_movies})"
    )

    g.nodes["movie"].data["genre"] = movie_feats

    # Optional: store ratings on edges
    g.edges["rates"].data["rating"] = torch.tensor(
        train_pos["rating"].values, dtype=torch.float32
    )

    # === Save graph ===
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    dgl.save_graphs(out_path, g)

    print("✅ Graph construction complete.")
    print(f"Users:  {num_users}")
    print(f"Movies: {num_movies}")
    print(f"Edges:  {g.num_edges(('user','rates','movie'))}")
    print(f"Saved graph to: {out_path}")

    return g
