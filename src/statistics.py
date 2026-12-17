"""Paired bootstrap over users (ratings/ranking) or movies (classification)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SEED

BOOTSTRAPS = 1000


def metric_from_totals(totals, metric):
    totals = np.asarray(totals)
    if metric == "rmse":
        return np.sqrt(totals[..., 0] / totals[..., 1])
    if metric in ["mae", "precision_at_5", "recall_at_5", "ndcg_at_5"]:
        return totals[..., 0] / totals[..., 1]
    # Contributions are TN, FP, FN, TP; compute both classes explicitly.
    tn, fp, fn, tp = np.moveaxis(totals, -1, 0)
    positive = np.divide(2 * tp, 2 * tp + fp + fn,
                         out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    negative = np.divide(2 * tn, 2 * tn + fp + fn,
                         out=np.zeros_like(tn, dtype=float), where=(2 * tn + fp + fn) > 0)
    return (positive + negative) / 2


def contributions(frame, prediction, task, metric):
    if task == "classification":
        y, p = frame.popular.to_numpy(), np.asarray(prediction)
        return np.column_stack([(y == a) & (p == b) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]])
    error = frame.rating.to_numpy() - np.asarray(prediction)
    values = error ** 2 if metric == "rmse" else np.abs(error)
    grouped = pd.DataFrame({"user": frame.user_id.to_numpy(), "value": values}).groupby("user", sort=True).agg(
        total=("value", "sum"), count=("value", "size"))
    return grouped.to_numpy()


def interval(values, metric, paired=None, repetitions=BOOTSTRAPS):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), size=repetitions)
    estimates = metric_from_totals(weights @ values, metric)
    estimate = float(metric_from_totals(values.sum(axis=0), metric))
    if paired is not None:
        paired = np.asarray(paired, dtype=float)
        if paired.shape != values.shape:
            raise ValueError("Paired bootstrap needs aligned groups")
        estimates -= metric_from_totals(weights @ paired, metric)
        estimate -= float(metric_from_totals(paired.sum(axis=0), metric))
    lower, upper = np.quantile(estimates, [.025, .975])
    return {"estimate": estimate, "ci_low": float(lower), "ci_high": float(upper),
            "bootstrap_groups": len(values), "bootstrap_repetitions": repetitions}


def supervised_intervals(frame, predictions, task, out):
    metric = "f1_macro" if task == "classification" else "rmse"
    rows = []
    for key, pred in predictions.items():
        rows.append({"model": key, "metric": metric, "comparison": "absolute",
                     **interval(contributions(frame, pred, task, metric), metric)})
    if task == "classification":
        families, pairs = ["LogisticRegression", "RandomForest"], [
            ("with_audience", "with_clusters"), ("with_clusters", "with_text")]
    else:
        families, pairs = ["Ridge", "HistGradientBoosting"], [
            ("item_only", "with_users"), ("with_users", "with_clusters"), ("with_clusters", "with_text")]
    for family in families:
        for before, after in pairs:
            a, b = family + "/" + before, family + "/" + after
            rows.append({"model": b, "metric": metric, "comparison": "after_minus_before",
                         "reference": a,
                         **interval(contributions(frame, predictions[b], task, metric), metric,
                                    paired=contributions(frame, predictions[a], task, metric))})
    reference = "HistoricalThreshold/item_only" if task == "classification" else "HistoricalMean/item_only"
    for key, prediction in predictions.items():
        if key.startswith(tuple(families)):
            rows.append({"model": key, "reference": reference, "metric": metric,
                         "comparison": "after_minus_historical_baseline",
                         **interval(contributions(frame, prediction, task, metric), metric,
                                    paired=contributions(frame, predictions[reference], task, metric))})
    result = pd.DataFrame(rows)
    result.to_csv(out / "metrics" / (task + "_uncertainty.csv"), index=False)
    return result
