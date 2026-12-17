from __future__ import annotations

import time
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .data import GENRES, SEED
from .statistics import contributions, interval
from .supervised import regression_metrics


def fit_bias(ratings, n_users, n_items, regularization=15, iterations=15):
    u = ratings.user_id.to_numpy() - 1
    i = ratings.item_id.to_numpy() - 1
    y = ratings.rating.to_numpy(float)
    mu = float(y.mean())
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    uc, ic = np.bincount(u, minlength=n_users), np.bincount(i, minlength=n_items)
    for _ in range(iterations):
        bu = np.bincount(u, weights=y - mu - bi[i], minlength=n_users) / (regularization + uc)
        bi = np.bincount(i, weights=y - mu - bu[u], minlength=n_items) / (regularization + ic)
    baseline = mu + bu[:, None] + bi[None, :]
    return baseline, mu, u, i, y - mu - bu[u] - bi[i]


def item_cf_scores(residual, observed, baseline, neighbors):
    gram = (residual.T @ residual).toarray()
    norms = np.sqrt(np.maximum(np.diag(gram), 0))
    denominator = norms[:, None] * norms[None, :]
    sim = np.divide(gram, denominator, out=np.zeros_like(gram), where=denominator > 0)
    overlaps = (observed.T @ observed).toarray()
    sim *= overlaps / (overlaps + 20.0)
    np.fill_diagonal(sim, 0)
    sim = np.maximum(sim, 0)
    neighbors = min(neighbors, max(1, sim.shape[1] - 1))
    chosen = np.argsort(-sim, axis=1, kind="stable")[:, :neighbors]
    weights = np.zeros_like(sim)
    weights[np.arange(len(sim))[:, None], chosen] = sim[np.arange(len(sim))[:, None], chosen]
    numer = residual @ weights.T
    denom = observed @ np.abs(weights).T
    adjustment = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1e-12)
    return baseline + adjustment


def als_scores(residual, baseline, rank=16, regularization=10, iterations=15):
    """Explicit-feedback, bias-centered alternating least squares, observed entries only."""
    rng = np.random.default_rng(SEED)
    p = rng.normal(0, .1, (residual.shape[0], rank))
    q = rng.normal(0, .1, (residual.shape[1], rank))
    by_user = residual.tocsr()
    by_item = residual.T.tocsr()
    penalty = regularization * np.eye(rank)
    for _ in range(iterations):
        for matrix, source, destination in [(by_user, q, p), (by_item, p, q)]:
            for entity in range(matrix.shape[0]):
                lo, hi = matrix.indptr[entity:entity + 2]
                indices, target = matrix.indices[lo:hi], matrix.data[lo:hi]
                if len(indices) == 0:
                    destination[entity] = 0
                    continue
                factors = source[indices]
                destination[entity] = np.linalg.solve(factors.T @ factors + penalty, factors.T @ target)
    return baseline + p @ q.T


def seen_mask(ratings, n_users, n_items):
    mask = np.zeros((n_users, n_items), dtype=bool)
    mask[ratings.user_id.to_numpy() - 1, ratings.item_id.to_numpy() - 1] = True
    return mask


def top_k(scores, seen, k=5, allowed=None):
    eligible = ~seen
    if allowed is not None:
        eligible = eligible & allowed
    values = np.where(eligible, scores, -np.inf)
    # Stable tie break: lower movie ID first, independent of test labels.
    indices = np.argsort(-values, axis=1, kind="stable")[:, :k]
    valid = np.take_along_axis(eligible, indices, axis=1)
    return indices, valid


def ranking_metrics(scores, frame, seen, k=5, allowed=None, catalog=None):
    catalog = np.ones_like(seen) if catalog is None else np.broadcast_to(catalog, seen.shape)
    candidates = catalog if allowed is None else catalog & allowed
    recs, valid = top_k(scores, seen, k, candidates)
    per_user = []
    excluded_relevant = 0
    for user_id, group in frame.groupby("user_id", sort=True):
        uid = int(user_id) - 1
        positives = {int(x) - 1 for x in group.loc[group.rating >= 4, "item_id"]
                     if not seen[uid, int(x) - 1]}
        relevant = {iid for iid in positives if catalog[uid, iid]}
        excluded_relevant += len(positives - relevant)
        if not relevant:
            continue
        recommended = set(recs[uid, valid[uid]])
        hits = len(recommended & relevant)
        dcg = sum(float(iid in relevant) / np.log2(rank + 2)
                  for rank, iid in enumerate(recs[uid]) if valid[uid, rank])
        ideal = sum(1 / np.log2(rank + 2) for rank in range(min(k, len(relevant))))
        possible = len({iid for iid in relevant if candidates[uid, iid]})
        per_user.append({"user_id": user_id, "hits": hits, "relevant_items": len(relevant),
                         "recommended_items": len(recommended), "precision_at_5": hits / k,
                         "recall_at_5": hits / len(relevant), "ndcg_at_5": dcg / ideal,
                         "hit_rate_at_5": float(hits > 0),
                         "candidate_items": int((candidates[uid] & ~seen[uid]).sum()),
                         "restriction_relevance_retention": possible / len(relevant)})
    details = pd.DataFrame(per_user, columns=["user_id", "hits", "relevant_items", "recommended_items",
        "precision_at_5", "recall_at_5", "ndcg_at_5", "hit_rate_at_5", "candidate_items", "restriction_relevance_retention"])
    evaluated_users = np.sort(frame.user_id.unique()) - 1
    covered = recs[evaluated_users][valid[evaluated_users]]
    metrics = {c: float(details[c].mean()) if len(details) else 0.0 for c in [
        "precision_at_5", "recall_at_5", "ndcg_at_5", "hit_rate_at_5", "candidate_items", "restriction_relevance_retention"]}
    metrics.update({"ranking_users": len(details), "test_users": len(evaluated_users),
                    "ranking_user_fraction": len(details) / len(evaluated_users),
                    "excluded_unavailable_relevant": excluded_relevant,
                    "catalog_coverage": len(set(covered)) / scores.shape[1]})
    return metrics, details


def cluster_candidates(fit, labels, n_users, top_clusters=2):
    label = np.asarray(labels, dtype=int)
    n_clusters = int(label.max()) + 1
    sums = np.zeros((n_users, n_clusters))
    counts = np.zeros_like(sums)
    uid, iid = fit.user_id.to_numpy() - 1, fit.item_id.to_numpy() - 1
    np.add.at(sums, (uid, label[iid]), fit.rating.to_numpy())
    np.add.at(counts, (uid, label[iid]), 1)
    preference = (sums + 5 * fit.rating.mean()) / (counts + 5)
    # An entirely unobserved cluster is not evidence of preference.
    preference[counts == 0] = -np.inf
    favorites = np.argsort(-preference, axis=1, kind="stable")[:, :min(top_clusters, n_clusters)]
    allowed = (label[None, :, None] == favorites[:, None, :]).any(axis=2)
    allowed &= counts[:, label] > 0
    allowed[counts.sum(axis=1) == 0, :] = True
    return allowed


def available_catalog(items, observed, cutoff):
    """A release date or a pre-cutoff observation establishes item availability."""
    known = set(observed.loc[observed.timestamp <= cutoff, "item_id"])
    return (items.release_timestamp.le(cutoff) | items.item_id.isin(known)).to_numpy()[None, :]


def fit_candidates(fit, nu, ni):
    start = time.perf_counter()
    baseline, mu, uid, iid, residual_values = fit_bias(fit, nu, ni)
    bias_duration = time.perf_counter() - start
    residual = csr_matrix((residual_values, (uid, iid)), shape=(nu, ni))
    observed = csr_matrix((np.ones(len(fit)), (uid, iid)), shape=(nu, ni))
    counts = np.bincount(iid, minlength=ni)
    sums = np.bincount(iid, weights=fit.rating.to_numpy(), minlength=ni)
    item_mean = np.broadcast_to((sums + 10 * mu) / (counts + 10), (nu, ni)).copy()
    scores = {"GlobalMean": np.full((nu, ni), mu), "ItemMean": item_mean,
              "MostPopular": np.broadcast_to(np.log1p(counts), (nu, ni)).copy(), "Bias": baseline}
    durations = {key: 0.0 for key in scores}
    durations["Bias"] = bias_duration
    parameters = {key: {} for key in scores}
    for neighbors in [20, 40, 80]:
        start = time.perf_counter()
        key = "ItemCF_k" + str(neighbors)
        scores[key] = item_cf_scores(residual, observed, baseline, neighbors)
        durations[key] = time.perf_counter() - start
        parameters[key] = {"neighbors": neighbors, "overlap_shrinkage": 20}
    for rank in [16, 32]:
        for penalty in [2, 10, 30]:
            start = time.perf_counter()
            key = f"ALS_rank{rank}_reg{penalty}"
            scores[key] = als_scores(residual, baseline, rank=rank, regularization=penalty)
            durations[key] = time.perf_counter() - start
            parameters[key] = {"rank": rank, "regularization": penalty, "iterations": 15}
    rating_scores = dict(scores)
    rating_scores["MostPopular"] = item_mean
    return scores, rating_scores, durations, parameters


def recommender_intervals(frame, predictions, details, selected, out):
    rows = []
    for name, prediction in predictions.items():
        values = contributions(frame, prediction, "regression", "rmse")
        rows.append({"model": name, "metric": "rmse", "comparison": "absolute", **interval(values, "rmse")})
    for name, users in details.items():
        for metric in ["precision_at_5", "recall_at_5", "ndcg_at_5"]:
            values = np.column_stack([users[metric], np.ones(len(users))])
            rows.append({"model": name, "metric": metric, "comparison": "absolute", **interval(values, metric)})
    reference = selected["chosen_cf"]
    best_als = selected["best_als"]
    comparisons = [(selected["rating_best"], "Bias", "rmse"),
                   (best_als, "MostPopular", "recall_at_5"),
                   ("WithinItemCluster", reference, "recall_at_5"),
                   ("WithinTextCluster", reference, "recall_at_5")]
    for after, before, metric in comparisons:
        if metric == "rmse":
            a = contributions(frame, predictions[after], "regression", metric)
            b = contributions(frame, predictions[before], "regression", metric)
        else:
            a_users, b_users = details[after].sort_values("user_id"), details[before].sort_values("user_id")
            np.testing.assert_array_equal(a_users.user_id, b_users.user_id)
            a = np.column_stack([a_users[metric], np.ones(len(a_users))])
            b = np.column_stack([b_users[metric], np.ones(len(b_users))])
        rows.append({"model": after, "reference": before, "metric": metric,
                     "comparison": "after_minus_before", **interval(a, metric, paired=b)})
    pd.DataFrame(rows).to_csv(out / "metrics" / "recommender_uncertainty.csv", index=False)


def run_recommenders(splits, users, items, user_features, item_features, out, protocol="global"):
    fit = pd.concat([splits["history"], splits["train"]], ignore_index=True) if "history" in splits else splits["train"]
    nu, ni = len(users), len(items)
    validation_seen = seen_mask(fit, nu, ni)
    test_seen = seen_mask(pd.concat([fit, splits["validation"]]), nu, ni)
    scores, rating_scores, durations, parameters = fit_candidates(fit, nu, ni)
    # Choose CF neighborhood with validation RMSE only, then compare restrictions.
    vf = splits["validation"]
    vu, vi = vf.user_id.to_numpy() - 1, vf.item_id.to_numpy() - 1
    chosen_cf = min([s for s in scores if s.startswith("ItemCF")],
                    key=lambda s: regression_metrics(vf.rating, np.clip(rating_scores[s][vu, vi], 1, 5))["rmse"])
    restrictions = {}
    for key, col in [("WithinItemCluster", "item_cluster"), ("WithinTextCluster", "item_text_cluster")]:
        scores[key] = scores[chosen_cf]
        rating_scores[key] = rating_scores[chosen_cf]
        durations[key] = 0.0
        parameters[key] = {"score_model": chosen_cf, "preferred_clusters": 2}
        restrictions[key] = cluster_candidates(fit, item_features[col], nu)
    catalogs = {s: available_catalog(items, fit, int(splits[s].timestamp.min())) if protocol == "global"
                else np.ones((1, ni), bool) for s in ["validation", "test"]}
    rows, per_user, all_test_predictions = [], {}, {}
    for name, matrix in scores.items():
        for split, seen in [("validation", validation_seen), ("test", test_seen)]:
            frame = splits[split]
            u, i = frame.user_id.to_numpy() - 1, frame.item_id.to_numpy() - 1
            ranking, details = ranking_metrics(matrix, frame, seen, allowed=restrictions.get(name), catalog=catalogs[split])
            per_user[(name, split)] = details
            prediction = np.clip(rating_scores[name][u, i], 1, 5)
            if split == "test":
                all_test_predictions[name] = prediction
            rows.append({"model": name, "split": split,
                         **regression_metrics(frame.rating, prediction),
                         **ranking, "fit_seconds": durations[name],
                         "rating_model": chosen_cf if name in restrictions else "ItemMean" if name == "MostPopular" else name,
                         "restricted_candidates": name in restrictions})
    results = pd.DataFrame(rows)
    val = results[results.split == "validation"]
    # Restrictions only affect ranking, so exclude duplicate rating models here.
    rating_best = val[~val.restricted_candidates & val.model.ne("MostPopular")].sort_values(["rmse", "model"]).iloc[0].model
    ranking_best = val.sort_values(["recall_at_5", "precision_at_5", "model"],
                                  ascending=[False, False, True]).iloc[0].model
    best_als = val[val.model.str.startswith("ALS")].sort_values(["rmse", "model"]).iloc[0].model
    result_test = splits["test"].copy()
    result_test["prediction"] = all_test_predictions[rating_best]
    result_test = result_test.merge(item_features, left_on="item_id", right_index=True).merge(
        user_features, left_on="user_id", right_index=True)
    known_u, known_i = set(fit.user_id), set(fit.item_id)
    result_test["history_group"] = ["cold_both" if u not in known_u and i not in known_i
            else "cold_user" if u not in known_u else "cold_item" if i not in known_i else "warm"
            for u, i in zip(result_test.user_id, result_test.item_id)]
    result_test["age_group"] = pd.cut(result_test.age, [0, 18, 30, 45, 120],
                                      labels=["<=18", "19-30", "31-45", ">45"])
    results.to_csv(out / "metrics" / "recommenders.csv", index=False)
    result_test[["user_id", "item_id", "rating", "prediction", "history_group"]].to_csv(
        out / "metrics" / "recommender_predictions.csv", index=False)
    per_user[(ranking_best, "test")].to_csv(out / "metrics" / "ranking_per_user.csv", index=False)
    all_predictions = splits["test"][["user_id", "item_id", "rating"]].copy()
    for name, prediction in all_test_predictions.items():
        all_predictions[name] = prediction
    all_predictions.to_csv(out / "metrics" / "recommender_all_predictions.csv", index=False)
    all_ranking = pd.concat([per_user[(name, "test")].assign(model=name) for name in scores], ignore_index=True)
    all_ranking.to_csv(out / "metrics" / "ranking_all_users.csv", index=False)

    # Representative active user, without using any test labels or outcomes.
    user_counts = fit.groupby("user_id").size()
    active_counts = user_counts[user_counts >= 30]
    sample_user = int((active_counts - active_counts.median()).abs().sort_values(kind="stable").index[0])
    allowed = catalogs["test"] if ranking_best not in restrictions else catalogs["test"] & restrictions[ranking_best]
    recommended, valid = top_k(scores[ranking_best], test_seen, allowed=allowed)
    ids = recommended[sample_user - 1, valid[sample_user - 1]] + 1
    assert len(ids) == 5
    assert not test_seen[sample_user - 1, ids - 1].any()
    recommendations = items.set_index("item_id").loc[ids, ["title", *GENRES]].copy()
    recommendations["genres"] = recommendations[GENRES].apply(lambda r: ", ".join(r.index[r == 1]), axis=1)
    recommendations["user_id"] = sample_user
    recommendations["predicted_rating"] = np.clip(rating_scores[ranking_best][sample_user - 1, ids - 1], 1, 5)
    recommendations["ranking_score"] = scores[ranking_best][sample_user - 1, ids - 1]
    recommendations["rank"] = np.arange(1, len(ids) + 1)
    recommendations = recommendations.reset_index()[["user_id", "rank", "item_id", "title", "genres", "predicted_rating", "ranking_score"]]
    recommendations.to_csv(out / "recommendations.csv", index=False, encoding="utf-8-sig")
    info = {"protocol": protocol, "rating_best": rating_best, "ranking_best": ranking_best, "chosen_cf": chosen_cf,
            "best_als": best_als,
            "sample_user": sample_user, "fitted_ratings": len(fit),
            "sample_user_train_ratings": int(user_counts.loc[sample_user]),
            "sample_user_train_mean": float(fit.loc[fit.user_id == sample_user, "rating"].mean()),
            "cold_test_user_fraction": float((~splits["test"].user_id.isin(known_u)).mean()),
            "cold_test_item_fraction": float((~splits["test"].item_id.isin(known_i)).mean()),
            "selection_source": "validation only", "parameters": parameters}
    recommender_intervals(splits["test"], all_test_predictions,
                         {name: per_user[(name, "test")] for name in scores}, info, out)
    (out / "metrics" / "selected_models.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(out / "models" / "recommendation_snapshot.npz",
                        ranking_scores=scores[ranking_best], rating_scores=rating_scores[ranking_best],
                        seen=test_seen, allowed=np.broadcast_to(allowed, test_seen.shape),
                        catalog=np.broadcast_to(catalogs["test"], test_seen.shape))
    items[["item_id", "title", *GENRES]].to_csv(out / "models" / "movies.csv", index=False, encoding="utf-8-sig")
    return results, info, result_test, recommendations
