from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

SEED = 42
GENRES = ["unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
          "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
          "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download_and_load(root: Path):
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "ml-100k.zip"
    needed = ["u.data", "u.item", "u.user", "README"]
    if not all((raw / "ml-100k" / f).exists() for f in needed):
        if not archive.exists():
            print("Downloading official MovieLens 100K...", flush=True)
            response = requests.get(URL, timeout=90)
            response.raise_for_status()
            # An interrupted download must not become the cached dataset.
            import io
            with zipfile.ZipFile(io.BytesIO(response.content)) as candidate:
                if candidate.testzip() is not None:
                    raise ValueError("MovieLens archive failed its CRC check")
            temporary = archive.with_suffix(".download")
            temporary.write_bytes(response.content)
            temporary.replace(archive)
        with zipfile.ZipFile(archive) as zf:
            for name in needed:
                target = raw / "ml-100k" / name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(zf.read("ml-100k/" + name))
    folder = raw / "ml-100k"
    ratings = pd.read_csv(folder / "u.data", sep="\t",
                          names=["user_id", "item_id", "rating", "timestamp"])
    items = pd.read_csv(folder / "u.item", sep="|", encoding="latin-1",
                        names=["item_id", "title", "release_date", "video_date", "url"] + GENRES)
    users = pd.read_csv(folder / "u.user", sep="|", encoding="latin-1",
                        names=["user_id", "age", "gender", "occupation", "zip"])
    assert len(ratings) == 100_000 and len(items) == 1682 and len(users) == 943
    assert items.item_id.tolist() == list(range(1, len(items) + 1))
    assert users.user_id.tolist() == list(range(1, len(users) + 1))
    assert not ratings.duplicated(["user_id", "item_id"]).any()
    assert ratings.rating.between(1, 5).all()
    assert ratings.user_id.isin(users.user_id).all()
    assert ratings.item_id.isin(items.item_id).all()
    assert not ratings.isna().any().any()
    assert not users[["age", "gender", "occupation"]].isna().any().any()
    assert users.age.between(1, 110).all()
    assert not items[GENRES].isna().any().any()
    assert items[GENRES].isin([0, 1]).all().all()
    items["release_timestamp"] = pd.to_datetime(
        items.release_date, format="%d-%b-%Y", errors="coerce", utc=True).map(
            lambda date: date.timestamp() if pd.notna(date) else np.nan)
    items["year"] = pd.to_datetime(items.release_date, format="%d-%b-%Y", errors="coerce").dt.year
    title_year = items.title.str.extract(r"\((\d{4})\)")[0].astype(float)
    items["year"] = items.year.fillna(title_year).fillna(items.year.median())
    items["clean_title"] = items.title.map(clean_title)
    audit = {
        "source_url": URL, "ratings": len(ratings), "users": len(users), "items": len(items),
        "rating_min": int(ratings.rating.min()), "rating_max": int(ratings.rating.max()),
        "density": len(ratings) / (len(users) * len(items)), "duplicate_pairs": 0,
        "missing_release_dates": int(items.release_date.isna().sum()),
        "missing_titles": int(items.title.isna().sum()),
        "raw_sha256": {f: hashlib.sha256((folder / f).read_bytes()).hexdigest() for f in needed},
    }
    return ratings, users, items, audit


def clean_title(title):
    title = re.sub(r"\(\d{4}\)", " ", str(title)).lower()
    title = "".join(c for c in unicodedata.normalize("NFKD", title) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9\s]", " ", title)


def temporal_split(ratings):
    ordered = ratings.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
    cuts = []
    for fraction in [.50, .70, .85]:
        pos = int(len(ordered) * fraction)
        # Never put equal timestamps on opposite sides of a boundary.
        while pos < len(ordered) and ordered.iloc[pos].timestamp == ordered.iloc[pos - 1].timestamp:
            pos += 1
        cuts.append(pos)
    bounds = [0, *cuts, len(ordered)]
    splits = {name: ordered.iloc[a:b].copy() for name, a, b in
              zip(["history", "train", "validation", "test"], bounds[:-1], bounds[1:])}
    assert sum(map(len, splits.values())) == len(ratings)
    for left, right in zip(list(splits.values())[:-1], list(splits.values())[1:]):
        assert left.timestamp.max() < right.timestamp.min()
    return splits


def per_user_temporal_split(ratings, train_fraction=.70, validation_fraction=.15):
    """Preserve timestamp ties and at least one timestamp group in each interval.

    This estimates preference completion for known users; other users' observations
    may occur after an individual user's test period. It is not a global time split.
    """
    pieces = {name: [] for name in ["train", "validation", "test"]}
    for _, group in ratings.groupby("user_id", sort=True):
        group = group.sort_values(["timestamp", "item_id"])
        counts = group.groupby("timestamp", sort=True).size()
        if len(counts) < 3:
            raise ValueError("Each user needs at least three distinct timestamps")
        cumulative = counts.cumsum().to_numpy()
        a = int(np.argmin(np.abs(cumulative[:-2] - len(group) * train_fraction))) + 1
        candidates = np.arange(a + 1, len(counts))
        b = int(candidates[np.argmin(np.abs(cumulative[candidates - 1] -
                                         len(group) * (train_fraction + validation_fraction)))])
        cuts = [0, int(cumulative[a - 1]), int(cumulative[b - 1]), len(group)]
        for name, left, right in zip(pieces, cuts[:-1], cuts[1:]):
            pieces[name].append(group.iloc[left:right])
    return {name: pd.concat(frames, ignore_index=True) for name, frames in pieces.items()}


def clustering_matrix(frame, active):
    """Give numeric, binary and title blocks equal average energy.

    Rare one-hot/genre indicators are not divided by tiny standard deviations.
    Clip standardized continuous values so isolated outliers cannot dominate.
    Every scale is fitted on history-active entities only.
    """
    text = [c for c in frame if c.startswith("title_svd_")]
    binary = [c for c in frame if c not in text and frame[c].isin([0, 1]).all()]
    continuous = [c for c in frame if c not in text + binary]
    blocks = []
    active = np.asarray(active, dtype=bool)
    for columns, scale in [(continuous, True), (binary, False), (text, False)]:
        if not columns:
            continue
        values = frame[columns].to_numpy(float)
        if scale:
            scaler = StandardScaler().fit(values[active])
            values = np.clip(scaler.transform(values), -3, 3)
        energy = np.mean(np.sum(values[active] ** 2, axis=1))
        blocks.append(values / np.sqrt(max(energy, 1e-12)))
    return np.column_stack(blocks)


def cluster_search(frame, active, family, rows, out=None):
    all_x = clustering_matrix(frame, active)
    active = np.asarray(active, dtype=bool)
    x = all_x[active]
    candidates = []
    minimum_size = max(5, int(np.ceil(.02 * len(x))))
    for k in [3, 5, 8]:
        km = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        labels = km.fit_predict(x)
        score = silhouette_score(x, labels, sample_size=min(1000, len(x)), random_state=SEED)
        sizes = np.bincount(labels, minlength=k)
        replicate = KMeans(n_clusters=k, n_init=15, random_state=SEED + 1).fit_predict(x)
        row = {"family": family, "k": k, "silhouette": float(score),
               "inertia": float(km.inertia_), "fitted_entities": len(x),
               "min_cluster_size": int(sizes.min()), "required_min_size": minimum_size,
               "acceptable_size": bool(sizes.min() >= minimum_size),
               "davies_bouldin": davies_bouldin_score(x, labels),
               "calinski_harabasz": calinski_harabasz_score(x, labels),
               "seed_stability_ari": adjusted_rand_score(labels, replicate), "selected": False}
        rows.append(row)
        candidates.append((km, row))
    eligible = [(km, row) for km, row in candidates if row["acceptable_size"]]
    if not eligible:
        raise ValueError(f"All {family} clustering candidates contain undersized clusters")
    best, row = max(eligible, key=lambda candidate: candidate[1]["silhouette"])
    row["selected"] = True
    labels = best.predict(all_x)
    if out is not None:
        pca = PCA(n_components=2, random_state=SEED).fit(x)
        projection = pca.transform(all_x)
        pd.DataFrame({"entity_id": frame.index, "pc1": projection[:, 0], "pc2": projection[:, 1],
                      "cluster": labels, "used_for_fit": active}).to_csv(
                          out / "artifacts" / (family + "_projection.csv"), index=False)
    return labels, best.n_clusters


def make_features(history, users, items, out: Path):
    """All target-derived features use the disjoint history interval only."""
    global_mean = history.rating.mean()
    u = users.set_index("user_id")[["age", "gender", "occupation"]].copy()
    i = items.set_index("item_id")[["year", *GENRES]].copy()
    ug = history.groupby("user_id").rating.agg(["mean", "std", "count"])
    ig = history.groupby("item_id").rating.agg(["mean", "count"])
    u["user_history_mean"] = ug["mean"].reindex(u.index).fillna(global_mean)
    u["user_history_std"] = ug["std"].reindex(u.index).fillna(history.rating.std())
    u["user_history_log_count"] = np.log1p(ug["count"].reindex(u.index).fillna(0))
    count = ig["count"].reindex(i.index).fillna(0)
    i["item_history_mean"] = ((ig["mean"].reindex(i.index).fillna(global_mean) * count
                               + 10 * global_mean) / (count + 10))
    i["item_history_log_count"] = np.log1p(count)
    joined = history.merge(items[["item_id", *GENRES]], on="item_id", validate="many_to_one")
    for genre in GENRES:
        group = joined.loc[joined[genre] == 1].groupby("user_id").rating.agg(["sum", "count"])
        # Five pseudo-observations smooth very small genre samples.
        u["genre_mean_" + genre] = ((group["sum"] + 5 * global_mean) /
                                          (group["count"] + 5)).reindex(u.index).fillna(global_mean)
    text = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                          max_features=2500, sublinear_tf=True)
    tfidf = text.fit_transform(items.clean_title)
    svd = TruncatedSVD(n_components=16, random_state=SEED)
    text_matrix = svd.fit_transform(tfidf)
    text_cols = ["title_svd_" + str(j) for j in range(text_matrix.shape[1])]
    text_frame = pd.DataFrame(text_matrix, index=i.index, columns=text_cols)

    cluster_rows = []
    u_numeric = pd.get_dummies(u, columns=["gender", "occupation"], dtype=float)
    u["user_cluster"], user_k = cluster_search(u_numeric, u.index.isin(ug.index), "users", cluster_rows, out)
    item_struct = i.copy()
    i["item_cluster"], item_k = cluster_search(item_struct, count > 0, "items", cluster_rows, out)
    i["item_text_cluster"], text_k = cluster_search(pd.concat([item_struct, text_frame], axis=1),
                                                   count > 0, "items_with_title", cluster_rows, out)
    i = pd.concat([i, text_frame], axis=1)

    audience = history.merge(users[["user_id", "age", "gender"]], on="user_id")
    audience["female"] = audience.gender.eq("F").astype(float)
    audience["user_historical_average"] = audience.user_id.map(u.user_history_mean)
    audience["user_cluster"] = audience.user_id.map(u.user_cluster)
    ag = audience.groupby("item_id").agg(audience_age=("age", "mean"),
            audience_female_share=("female", "mean"), audience_mean_rating=("user_historical_average", "mean"))
    for col, default in [("audience_age", users.age.mean()),
                          ("audience_female_share", users.gender.eq("F").mean()),
                          ("audience_mean_rating", global_mean)]:
        i[col] = ag[col].reindex(i.index).fillna(default)
    shares = pd.crosstab(audience.item_id, audience.user_cluster, normalize="index")
    share_cols = []
    for c in range(user_k):
        col = "audience_cluster_" + str(c)
        share_cols.append(col)
        i[col] = shares[c].reindex(i.index).fillna(0)
    # Cluster IDs are categorical labels, never ordinal numbers.
    for col in ["item_cluster", "item_text_cluster"]:
        i[col] = i[col].astype(str)
    u["user_cluster"] = u.user_cluster.astype(str)
    groups = {
        "item_metadata": ["year", *GENRES],
        "item": ["year", *GENRES, "item_history_mean", "item_history_log_count"],
        "user": [c for c in u if c != "user_cluster"],
        "audience": ["audience_age", "audience_female_share", "audience_mean_rating"],
        "reg_clusters": ["item_cluster", "user_cluster"],
        "class_clusters": ["item_cluster", *share_cols],
        "text": text_cols,
    }
    u.to_csv(out / "artifacts" / "user_features.csv", encoding="utf-8-sig")
    i.to_csv(out / "artifacts" / "item_features.csv", encoding="utf-8-sig")
    pd.DataFrame(cluster_rows).to_csv(out / "metrics" / "clustering.csv", index=False)
    profiles = i.groupby("item_cluster")[GENRES + ["year", "item_history_mean", "item_history_log_count"]].mean()
    profiles["size"] = i.groupby("item_cluster").size()
    profiles.to_csv(out / "metrics" / "item_cluster_profiles.csv")
    user_profiles = u.groupby("user_cluster")[["age", "user_history_mean", "user_history_log_count"]].mean()
    user_profiles["size"] = u.groupby("user_cluster").size()
    user_profiles["history_active_users"] = u.loc[u.index.isin(ug.index)].groupby("user_cluster").size()
    user_profiles["female_share"] = users.set_index("user_id").gender.eq("F").groupby(u.user_cluster).mean()
    user_profiles.to_csv(out / "metrics" / "user_cluster_profiles.csv")
    metadata = {"global_history_mean": float(global_mean), "user_k": user_k,
                "item_k": item_k, "item_text_k": text_k, "tfidf_vocabulary_size": len(text.vocabulary_),
                "text_svd_components": len(text_cols),
                "text_explained_variance_ratio": float(svd.explained_variance_ratio_.sum()),
                "clustering_scaling": "equal energy numeric/binary/text blocks; clipped numeric z-scores",
                "cluster_minimum_size_rule": "max(5, ceil(0.02 * history-active entities))",
                "feature_source": "history only; static known catalog titles/demographics"}
    (out / "artifacts" / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return u, i, groups, metadata


def rating_features(ratings, user_features, item_features):
    return ratings.merge(item_features, left_on="item_id", right_index=True, validate="many_to_one").merge(
        user_features, left_on="user_id", right_index=True, validate="many_to_one")


def popularity_data(ratings, item_features, min_count=5):
    labels = ratings.groupby("item_id").rating.agg(target_mean="mean", target_count="count")
    labels = labels[labels.target_count >= min_count].copy()
    labels["popular"] = (labels.target_mean > 3.5).astype(int)
    return labels.join(item_features, how="left").reset_index()
