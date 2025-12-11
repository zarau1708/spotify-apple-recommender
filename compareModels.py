"""
compare_models.py

Compare:
  - Spotify-style collaborative filtering (CF) using real playlists
  - Apple-style content-based filtering (CB) using audio features
    from a Kaggle CSV or a synthetic fallback.

Assumptions:
  - spotify_import.py has already been run
  - so project_outputs/spotify_tracks_raw.csv exists
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from scipy.sparse import csr_matrix

# Paths
OUTPUT_DIR = Path("/Users/zaraumar/Desktop/Docs/RU/fall2025/introToDS/project_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ********** Utility **********

def save_df(df, name):
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {path}")
    return path

# ******** APPLE-STYLE CONTENT-BASED SIDE ********
def load_kaggle_spotify_csv(path=None):
    """
    Load Kaggle-style CSV with audio features.
    If no path is given, create a synthetic dataset.

    Expected / typical columns:
      track_name, artist_name, album_name,
      popularity, danceability, energy, valence, tempo,
      acousticness, instrumentalness, liveness
    """
    if path is not None and Path(path).exists():
        df = pd.read_csv(path)
        print(f"Loaded {path} with {len(df)} rows")
    else:
        # Synthetic fallback
        random.seed(42)
        titles = [f"song_{i}" for i in range(1, 201)]
        artists = [f"artist_{random.randint(1, 40)}" for _ in titles]
        albums = [f"album_{random.randint(1, 100)}" for _ in titles]

        df = pd.DataFrame({
            "track_name": titles,
            "artist_name": artists,
            "album_name": albums,
            "popularity": np.random.randint(5, 100, size=len(titles)),
            "danceability": np.random.rand(len(titles)),
            "energy": np.random.rand(len(titles)),
            "valence": np.random.rand(len(titles)),
            "tempo": np.random.uniform(60, 180, size=len(titles)),
            "acousticness": np.random.rand(len(titles)),
            "instrumentalness": np.random.rand(len(titles)),
            "liveness": np.random.rand(len(titles)),
        })
        print("Created synthetic sample dataset with", len(df), "rows")

    return df

"""
      normalize column names
      lowercase text
      drop duplicate (track, artist)
      create track_artist key
"""

def clean_tracks_df(df):
    df = df.copy()
    col_map = {
        "track_name": ["track_name", "track", "song_name", "title"],
        "artist_name": ["artist_name", "artist", "artistName"],
    }
    for standard, options in col_map.items():
        for opt in options:
            if opt in df.columns:
                df = df.rename(columns={opt: standard})
                break
        else:
            df[standard] = ""

    # Ensure album_name exists
    if "album_name" not in df.columns:
        df["album_name"] = ""
    # Normalize text
    for col in ["track_name", "artist_name", "album_name"]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    # Drop duplicates
    df = df.drop_duplicates(subset=["track_name", "artist_name"])
    # Ensure numeric feature columns exist
    for col in [
        "popularity", "danceability", "energy", "valence", "tempo",
        "acousticness", "instrumentalness", "liveness"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0
    # Key
    df["track_artist"] = df["track_name"] + " - " + df["artist_name"]
    return df.reset_index(drop=True)

"""
    Create scaled feature matrix with optional feature weighting
    feature_weights: 
       {"danceability": 1.5, "energy": 1.3, "valence": 1.7}
    to emphasize mood-like features (Apple-style).
"""

def create_feature_matrix(df, features=None, scaler="minmax", feature_weights=None):
    if features is None:
        features = [
            "danceability", "energy", "valence", "tempo",
            "acousticness", "instrumentalness", "liveness",
        ]

    X = pd.DataFrame()
    for c in features:
        if c in df.columns:
            X[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        else:
            X[c] = 0.0

    # Apply Apple-style mood weighting
    if feature_weights is not None:
        for feat, w in feature_weights.items():
            if feat in X.columns:
                X[feat] = X[feat] * float(w)

    if scaler == "minmax":
        s = MinMaxScaler()
    else:
        s = StandardScaler()

    Xs = s.fit_transform(X)
    return Xs, s, features

def build_content_recommender(df, features=None, scaler="minmax", feature_weights=None):
    Xs, s, feat_names = create_feature_matrix(
        df, features=features, scaler=scaler, feature_weights=feature_weights
    )
    sim = cosine_similarity(Xs)
    return {
        "df": df.reset_index(drop=True),
        "sim": sim,
        "features": feat_names,
        "scaler": s,
        "feature_weights": feature_weights,
    }

def recommend_content(model, seed_track_artist, top_k=10):
    df = model["df"]
    sim = model["sim"]

    # find index for seed
    if seed_track_artist not in df["track_artist"].values:
        matches = df[df["track_name"].str.contains(seed_track_artist.lower(), na=False)]
        if len(matches) == 0:
            raise ValueError("Seed track not found")
        idx = matches.index[0]
    else:
        idx = df.index[df["track_artist"] == seed_track_artist][0]

    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recs = []
    for i, score in scores[1: top_k + 1]:
        row = df.loc[i].to_dict()
        row["score"] = float(score)
        recs.append(row)

    return recs

# ------------------------------------------------------------
# LOAD SPOTIFY TRACKS (from importSpotify.py results)
# ------------------------------------------------------------
spotify_tracks_path = OUTPUT_DIR / "spotify_tracks_raw.csv"
spotify_tracks = pd.read_csv(spotify_tracks_path)

print("\nLoaded spotify_tracks_raw.csv:", spotify_tracks.shape)
print(spotify_tracks.head().to_string())


# ------------------------------------------------------------
# TEXT NORMALIZATION (for matching)
# ------------------------------------------------------------
def normalize_text(s):
    """Lowercase, strip, and remove common noise like 'remastered' or 'live'."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()

    remove_list = [
        " - remastered", "(remastered", "remaster",
        "- live", "(live", " - single", "(feat", "(with"
    ]
    for r in remove_list:
        s = s.replace(r, "")
    return s.strip()


# Build join key for Spotify tracks
spotify_tracks["clean_track_name"] = spotify_tracks["track_name"].apply(normalize_text)
spotify_tracks["clean_artist"] = spotify_tracks["artist"].apply(normalize_text)
spotify_tracks["join_key"] = spotify_tracks["clean_track_name"] + " - " + spotify_tracks["clean_artist"]


# ------------------------------------------------------------
# LOAD KAGGLE DATASET (Apple or Spotify dataset w/ popularity)
# ------------------------------------------------------------
kaggle_path = "/Users/zaraumar/Desktop/Docs/RU/fall2025/introToDS/apple_most_streamed.csv"
kaggle = pd.read_csv(kaggle_path)

print("\nKaggle dataset columns:", kaggle.columns.tolist())


# ------------------------------------------------------------
# AUTO-DETECT COLUMN NAMES
# ------------------------------------------------------------
def get_col(df, candidates, name):
    """Find the first matching column name in df."""
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find {name} column. Looked for: {candidates}")


track_col = get_col(
    kaggle,
    ["song", "track_name", "Track Name", "Track", "track", "Name", "Title"],
    "track name"
)

artist_col = get_col(
    kaggle,
    ["artist", "artist_name", "Artist Name", "Artist"],
    "artist name"
)

pop_col = get_col(
    kaggle,
    ["popularity", "Popularity", "popularity_score"],
    "popularity"
)

print(f"\nMatched Kaggle columns → track: {track_col}, artist: {artist_col}, popularity: {pop_col}")


# ------------------------------------------------------------
# CLEAN + BUILD JOIN KEY FOR KAGGLE
# ------------------------------------------------------------
kaggle["clean_track_name"] = kaggle[track_col].apply(normalize_text)
kaggle["clean_artist"] = kaggle[artist_col].apply(normalize_text)
kaggle["join_key"] = kaggle["clean_track_name"] + " - " + kaggle["clean_artist"]



# ------ Evaluation for content-based ------

def eval_popularity_bias_cb(recc_list, df_items):
    if len(recc_list) == 0:
        return {}
    names = [r["track_artist"] for r in recc_list]
    pop_map = df_items.set_index("track_artist")["popularity"].to_dict()
    pops = [pop_map.get(n, np.nan) for n in names]
    return {
        "avg_recommended_popularity": float(np.nanmean(pops)),
        "dataset_avg_popularity": float(df_items["popularity"].mean()),
    }

def eval_popularity_bias_normalized(recc_list, df_items, max_pop=None):
    """
    Normalizes popularity scores to 0–1 before comparing.
    - For Apple-style (0–100 popularity), max_pop=100
    - For Spotify CF (playlist-count popularity), max_pop = df_items['popularity'].max()
    """
    if len(recc_list) == 0:
        return {}

    # Extract item names
    if isinstance(recc_list[0], dict):
        names = [r["track_artist"] for r in recc_list]
    else:
        names = list(recc_list)

    pop_map = df_items.set_index("track_artist")["popularity"].to_dict()
    pops = [pop_map.get(n, 0) for n in names]

    if max_pop is None:
        max_pop = df_items["popularity"].max()

    # Normalize to 0–1 range
    pops_norm = [p / max_pop for p in pops]
    dataset_norm = df_items["popularity"].mean() / max_pop

    return {
        "avg_recommended_popularity_norm": float(np.mean(pops_norm)),
        "dataset_avg_popularity_norm": float(dataset_norm)
    }

def eval_diversity_cb(recc_list, df_items, cluster_labels):
    names = [r["track_artist"] for r in recc_list]
    clusters = [cluster_labels.get(n, -1) for n in names]
    unique_clusters = len(set(clusters))
    return {
        "unique_clusters": unique_clusters,
        "top_k": len(names),
        "diversity_ratio": unique_clusters / max(1, len(names)),
    }

def eval_similarity_distribution(seed_index, sim_matrix):
    arr = sim_matrix[seed_index]
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
    }

# -------------------------------------------------------------------
# SPOTIFY-STYLE COLLABORATIVE FILTERING SIDE
# -------------------------------------------------------------------

def build_interactions_from_spotify_tracks(track_df):
    """
    Build implicit user-item interactions from spotify_tracks_raw.csv.

    Each playlist = a 'user'
    Each track_id = an 'item'
    rating = 1.0 (implicit)
    """
    df = track_df[["playlist_id", "track_id"]].dropna().copy()
    df = df.drop_duplicates()
    df["rating"] = 1.0
    df = df.rename(columns={"playlist_id": "user_id", "track_id": "item_id"})
    return df

def compute_spotify_item_popularity(interactions_df):
    """
    How many playlists each track appears in.
    """
    pop = interactions_df.groupby("item_id")["rating"].sum()
    return pop

"""
    Build matrix factorization CF model using TruncatedSVD.
    - interactions_df: columns ['user_id', 'item_id', 'rating']
      (in your case rating = 1 for 'playlist contains track')
    Returns->
      - user_factors  (n_users x n_factors)
      - item_factors  (n_items x n_factors)
      - user_index    (user_id -> row index)
      - item_index    (item_id -> col index)
      - user_ids      (list of user_ids ordered by row)
      - item_ids      (list of item_ids ordered by col)
"""

def build_mf_cf_model(interactions_df, n_factors=40):
    df = interactions_df.copy()
    # Map ids to indices
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())

    user_index = {u: i for i, u in enumerate(user_ids)}
    item_index = {it: j for j, it in enumerate(item_ids)}

    rows = df["user_id"].map(user_index).values
    cols = df["item_id"].map(item_index).values
    data = df["rating"].astype(float).values

    n_users = len(user_ids)
    n_items = len(item_ids)

    # Build sparse user-item matrix R (n_users x n_items)
    R = csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

    # Number of latent factors cannot exceed min(n_users, n_items) - 1
    n_components = min(n_factors, max(2, min(n_users, n_items) - 1))

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(R)          # shape: n_users x n_components
    item_factors = svd.components_.T             # shape: n_items x n_components

    model = {
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_index": user_index,
        "item_index": item_index,
        "user_ids": user_ids,
        "item_ids": item_ids,
    }
    print(
        f"Matrix factorization CF model built "
        f"with {n_users} users, {n_items} items, {n_components} factors."
    )
    return model


def recommend_cf_mf(model, interactions_df, user_id, top_k=20):
    """
    Recommend items using the MF model for a given user_id.

    - Excludes items the user already interacted with.
    - Returns list of dicts: {'item_id': ..., 'score': ...}
    """
    user_index = model["user_index"]
    item_ids = model["item_ids"]
    user_factors = model["user_factors"]
    item_factors = model["item_factors"]

    if user_id not in user_index:
        raise ValueError(f"user_id {user_id} not found in model.")

    u_idx = user_index[user_id]
    u_vec = user_factors[u_idx]         # shape: (n_factors,)

    # Raw scores = dot product with each item factor
    scores = item_factors @ u_vec       # shape: (n_items,)

    # Mask out items the user has already interacted with
    user_items = set(
        interactions_df.loc[
            interactions_df["user_id"] == user_id, "item_id"
        ].tolist()
    )

    recs = []
    for it, score in zip(item_ids, scores):
        if it in user_items:
            continue
        recs.append({"item_id": it, "score": float(score)})

    recs = sorted(recs, key=lambda x: x["score"], reverse=True)
    return recs[:top_k]

def build_cf_model_from_interactions(interactions_df):
    """
    Try to build a Spotify-style CF model.

    Priority:
      1) Use Surprise SVD with cross-validation if available.
      2) Otherwise, use our own matrix factorization with TruncatedSVD.
    """
    try:
        from surprise import Dataset, Reader, SVD
        from surprise.model_selection import cross_validate
    except Exception:
        print(
            "Surprise not installed / not usable. "
            "Using matrix factorization with TruncatedSVD instead."
        )
        mf_model = build_mf_cf_model(interactions_df)
        return mf_model, "mf_truncatedsvd", {}

    # --- Surprise path (won't run on your current Python, but code stays here
    #     in case you ever run this in an environment where Surprise works) ---
    reader = Reader(rating_scale=(0, 1))
    data = Dataset.load_from_df(
        interactions_df[["user_id", "item_id", "rating"]],
        reader,
    )

    algo = SVD(n_factors=40, random_state=42)
    cv_results = cross_validate(
        algo, data, measures=["RMSE", "MAE"], cv=3, verbose=False
    )

    full_trainset = data.build_full_trainset()
    algo.fit(full_trainset)

    print("Spotify-style CF (Surprise SVD) — cross-validation:")
    for m in ["test_rmse", "test_mae"]:
        vals = cv_results[m]
        print(f"  {m}: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}")

    return algo, "surprise", cv_results

def recommend_cf_surprise_items(algo, user_id, item_ids, top_k=20):
    preds = []
    for it in item_ids:
        p = algo.predict(str(user_id), str(it))
        preds.append({"item_id": it, "predicted_rating": float(p.est)})
    preds = sorted(preds, key=lambda x: x["predicted_rating"], reverse=True)
    return preds[:top_k]

def popularity_recommender(interactions_df, top_k=20):
    counts = interactions_df.groupby("item_id")["rating"].sum().sort_values(ascending=False)
    top_ids = counts.index.tolist()[:top_k]
    return [{"item_id": iid, "score": float(counts.loc[iid])} for iid in top_ids]

# ------ Evaluation for CF ------

def eval_popularity_bias_spotify(recs, item_popularity_series):
    if len(recs) == 0:
        return {}
    ids = [r["item_id"] for r in recs]
    pops = item_popularity_series.reindex(ids).fillna(0.0)
    return {
        "avg_recommended_popularity": float(pops.mean()),
        "dataset_avg_popularity": float(item_popularity_series.mean()),
    }

def eval_artist_diversity(recs, track_df):
    if len(recs) == 0:
        return {}
    id_to_artist = track_df.set_index("track_id")["artist"].to_dict()
    artists = [id_to_artist.get(r["item_id"]) for r in recs]
    artists = [a for a in artists if a is not None]
    unique_artists = len(set(artists))
    top_k = len(recs)
    return {
        "unique_artists": unique_artists,
        "top_k": top_k,
        "diversity_ratio": unique_artists / max(1, top_k),
    }



# MASTER: CF vs CONTENT-BASED COMPARISON

def run_cf_vs_content_comparison(kaggle_csv_path=None, top_k=20):
    """
    1) Apple-style content-based model (mood-weighted features).
    2) Spotify-style CF (real playlists with Surprise SVD, plus metrics).
    3) Save comparison_summary.json in OUTPUT_DIR.
    """

    # ---------- APPLE-STYLE CONTENT-BASED ----------
    print("\n=== Apple-style Content-Based (Synthetic/Kaggle) ===")
    df = load_kaggle_spotify_csv(kaggle_csv_path)
    df_clean = clean_tracks_df(df)

    mood_weights = {
        "danceability": 1.5,
        "energy": 1.3,
        "valence": 1.7,
    }

    Xs, scaler_obj, feats = create_feature_matrix(
        df_clean, scaler="minmax", feature_weights=mood_weights
    )
    k = min(8, max(2, int(len(df_clean) // 30)))
    kmeans = KMeans(n_clusters=k, random_state=42).fit(Xs)
    df_clean["cluster"] = kmeans.labels_

    cb_model = build_content_recommender(
        df_clean, scaler="minmax", feature_weights=mood_weights
    )
    seed_track = df_clean["track_artist"].iloc[0]
    print("Apple-style seed track:", seed_track)

    cb_recs = recommend_content(cb_model, seed_track, top_k=top_k)
    cluster_map = df_clean.set_index("track_artist")["cluster"].to_dict()

    cb_pop_eval = eval_popularity_bias_cb(cb_recs, df_clean)
    cb_div_eval = eval_diversity_cb(cb_recs, df_clean, cluster_map)
    cb_sim_stats = eval_similarity_distribution(0, cb_model["sim"])

    # ---------- SPOTIFY-STYLE CF ----------
    print("\n=== Spotify-style Collaborative Filtering (Real Playlists) ===")
    spotify_tracks_path = OUTPUT_DIR / "spotify_tracks_raw.csv"
    if not spotify_tracks_path.exists():
        print("spotify_tracks_raw.csv not found.")
        print("Run spotify_import.py first to create it, then rerun this script.")
        return

    sp_df = pd.read_csv(spotify_tracks_path)

    interactions = build_interactions_from_spotify_tracks(sp_df)
    print(
        f"Built {len(interactions)} interactions from "
        f"{interactions['user_id'].nunique()} playlists and "
        f"{interactions['item_id'].nunique()} unique tracks."
    )

    item_pop = compute_spotify_item_popularity(interactions)

    cf_model, cf_mode, cv_results = build_cf_model_from_interactions(interactions)

    example_user = interactions["user_id"].iloc[0]
    print("Example CF user (playlist_id):", example_user)

    if cf_mode == "surprise":
        # Surprise SVD recommendations
        item_ids = sp_df["track_id"].dropna().unique().tolist()
        cf_recs = recommend_cf_surprise_items(
            cf_model, example_user, item_ids, top_k=top_k
        )
    elif cf_mode == "mf_truncatedsvd":
        # Our sklearn MF recommender
        cf_recs = recommend_cf_mf(cf_model, interactions, example_user, top_k=top_k)
    else:
        # Fallback: pure popularity
        cf_recs = popularity_recommender(interactions, top_k=top_k)


    cf_pop_eval = eval_popularity_bias_spotify(cf_recs, item_pop)
    cf_div_eval = eval_artist_diversity(cf_recs, sp_df)

    # ---------- SUMMARY + SAVE ----------
    summary = {
        "apple_style_content_based": {
            "n_items": int(len(df_clean)),
            "features_used": feats,
            "feature_weights": mood_weights,
            "seed_track": seed_track,
            "popularity_eval": cb_pop_eval,
            "diversity_eval": cb_div_eval,
            "similarity_distribution": cb_sim_stats,
        },
        "spotify_style_cf": {
            "n_tracks": int(sp_df["track_id"].nunique()),
            "n_playlists": int(sp_df["playlist_id"].nunique()),
            "example_playlist_id": str(example_user),
            "cf_mode": cf_mode,
            "cv_results": {
                k: list(map(float, v)) for k, v in cv_results.items()
            } if cf_mode == "surprise" else {},
            "popularity_eval": cf_pop_eval,
            "diversity_eval": cf_div_eval,
        },
    }

    print("\n=== COMPARISON SUMMARY ===")
    from pprint import pprint as _pprint
    _pprint(summary)

    out_path = OUTPUT_DIR / "comparison_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved comparison summary → {out_path}")


#*******MATPLOTLIB VISUALIZATION***************

import json
import numpy as np
import matplotlib.pyplot as plt

def plot_comparison():
    # Use the same OUTPUT_DIR as the rest of the script
    summary_path = OUTPUT_DIR / "comparison_summary.json"

    if not summary_path.exists():
        print(f"comparison_summary.json not found at {summary_path}. "
              "Run run_cf_vs_content_comparison() first.")
        return

    # ---- 1. Load comparison summary ----
    with open(summary_path, "r") as f:
        summary = json.load(f)

    apple = summary["apple_style_content_based"]
    spotify = summary["spotify_style_cf"]

    # ---- 2. Compute normalized popularity ----
    # Apple: popularity is a 0–100 score
    apple_rec_pop = apple["popularity_eval"]["avg_recommended_popularity"]
    apple_ds_pop  = apple["popularity_eval"]["dataset_avg_popularity"]
    apple_max_pop = 100.0  # scale is 0–100

    apple_rec_pop_norm = apple_rec_pop / apple_max_pop
    apple_ds_pop_norm  = apple_ds_pop / apple_max_pop

    # Spotify: popularity = "how many playlists contain this track"
    spotify_rec_pop = spotify["popularity_eval"]["avg_recommended_popularity"]
    spotify_ds_pop  = spotify["popularity_eval"]["dataset_avg_popularity"]
    spotify_max_pop = float(spotify["n_playlists"])  # max = number of playlists

    spotify_rec_pop_norm = spotify_rec_pop / spotify_max_pop
    spotify_ds_pop_norm  = spotify_ds_pop / spotify_max_pop

    models = ["Apple Content-Based", "Spotify CF"]
    rec_norm = [apple_rec_pop_norm, spotify_rec_pop_norm]
    ds_norm  = [apple_ds_pop_norm,  spotify_ds_pop_norm]

    # ---- 3. Diversity ratios ----
    diversity_ratios = [
        apple["diversity_eval"]["diversity_ratio"],
        spotify["diversity_eval"]["diversity_ratio"],
    ]

    # ---- 4. Apple similarity stats ----
    sim_stats = apple["similarity_distribution"]
    sim_labels = ["Mean", "Median", "Std Dev"]
    sim_values = [sim_stats["mean"], sim_stats["median"], sim_stats["std"]]

    # ---- 5. Build final 1×3 figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # (a) Normalized popularity bias
    ax = axes[0]
    ax.bar(models, rec_norm)
    ax.plot(models, ds_norm, marker="o", linestyle="--", label="Dataset Avg")
    ax.set_title("Normalized Popularity Bias")
    ax.set_ylabel("Normalized Popularity (0–1)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()

    # (b) Diversity comparison
    ax = axes[1]
    ax.bar(models, diversity_ratios)
    ax.set_title("Recommendation Diversity")
    ax.set_ylabel("Diversity Ratio (Unique Groups / Top-K)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # (c) Apple similarity statistics
    ax = axes[2]
    ax.bar(sim_labels, sim_values)
    ax.set_title("Apple Content-Based Similarity Stats")
    ax.set_ylabel("Cosine Similarity")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.show()

# MAIN
if __name__ == "__main__":
    print("Compare Spotify-style CF vs Apple-style content-based.\n")

    kaggle_path = input(
        "Enter full path to Kaggle CSV for Apple-style model "
        "(or press Enter to use synthetic data): "
    ).strip()

    if kaggle_path == "":
        run_cf_vs_content_comparison(kaggle_csv_path=None)
    else:
        run_cf_vs_content_comparison(kaggle_csv_path=kaggle_path)

    plot_comparison()
