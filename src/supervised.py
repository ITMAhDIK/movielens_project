from __future__ import annotations

import json
import inspect
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, precision_score, recall_score,
                             root_mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import SEED, GENRES, popularity_data, rating_features
from .statistics import supervised_intervals


def preprocessing(frame, columns):
    categorical = [c for c in columns if frame[c].dtype == object or isinstance(frame[c].dtype, pd.StringDtype)]
    numeric = [c for c in columns if c not in categorical]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], remainder="drop", sparse_threshold=0)


def classification_metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def regression_metrics(y, pred):
    return {"rmse": root_mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred)}


def run_classification(splits, item_features, groups, out):
    frames = {s: popularity_data(splits[s], item_features) for s in ["train", "validation", "test"]}
    train = frames["train"]
    variants = {
        "metadata_only": groups["item_metadata"],
        "item_only": groups["item"],
        "with_audience": groups["item"] + groups["audience"],
        "with_clusters": groups["item"] + groups["audience"] + groups["class_clusters"],
        "with_text": groups["item"] + groups["audience"] + groups["class_clusters"] + groups["text"],
    }
    def logistic(c):
        penalty = {"alpha": 1 / c} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": c}
        return LogisticRegression(**penalty, max_iter=3000, random_state=SEED)

    factories = {
        "LogisticRegression": [(str(c), lambda c=c: logistic(c)) for c in [.1, 1, 10]],
        "RandomForest": [(str(leaf), lambda leaf=leaf: RandomForestClassifier(
            n_estimators=200, min_samples_leaf=leaf, max_features=.8, n_jobs=1,
            random_state=SEED)) for leaf in [3, 8]],
    }
    fitted, timing, search_rows, candidates_by_key = {}, {}, [], {}
    for name, candidates in factories.items():
        for variant, columns in variants.items():
            best = None
            for parameter, factory in candidates:
                start = time.perf_counter()
                model = Pipeline([("prepare", preprocessing(train, columns)), ("model", factory())])
                model.fit(train, train.popular)
                duration = time.perf_counter() - start
                metrics = classification_metrics(frames["validation"].popular, model.predict(frames["validation"]))
                search_rows.append({"model": name, "features": variant, "parameter": parameter,
                                    **metrics, "fit_seconds": duration})
                candidates_by_key[(name, variant, parameter)] = (model, duration)
                score = (metrics["f1_macro"], metrics["accuracy"])
                if best is None or score > best[0]:
                    best = (score, model, duration, parameter)
            key = name + "/" + variant
            fitted[key], timing[key] = best[1], best[2]
        reference = max([r for r in search_rows if r["model"] == name and r["features"] == "with_audience"],
                        key=lambda r: (r["f1_macro"], r["accuracy"]))["parameter"]
        for variant in variants:
            fitted[name + "/" + variant], timing[name + "/" + variant] = candidates_by_key[(name, variant, reference)]
        for row in search_rows:
            if row["model"] == name:
                row["selected_for_variant"] = row["parameter"] == reference
                row["tuning_reference"] = "with_audience"
    baseline = Pipeline([("prepare", preprocessing(train, variants["item_only"])),
                         ("model", DummyClassifier(strategy="most_frequent"))]).fit(train, train.popular)
    fitted["Majority/item_only"], timing["Majority/item_only"] = baseline, 0.0
    rows, test_predictions = [], {}
    for key, model in [*fitted.items(), ("HistoricalThreshold/item_only", None)]:
        name, variant = key.split("/")
        for split in ["validation", "test"]:
            frame = frames[split]
            pred = model.predict(frame) if model is not None else frame.item_history_mean.gt(3.5).astype(int).to_numpy()
            rows.append({"model": name, "features": variant, "split": split,
                         "n_items": len(frame), **classification_metrics(frame.popular, pred),
                         "fit_seconds": timing.get(key, 0.0)})
            if split == "test":
                test_predictions[key] = pred
    pd.DataFrame(search_rows).to_csv(out / "metrics" / "classification_search.csv", index=False)
    results = pd.DataFrame(rows)
    selected = results[results.split == "validation"].sort_values(
        ["f1_macro", "accuracy", "model", "features"], ascending=[False, False, True, True]).iloc[0]
    key = selected.model + "/" + selected.features
    test = frames["test"].copy()
    test["prediction"] = test_predictions[key]
    test["error"] = test.popular.ne(test.prediction).astype(float)
    matrix = confusion_matrix(test.popular, test.prediction, labels=[0, 1])
    pd.DataFrame(matrix, index=["actual_not_popular", "actual_popular"],
                 columns=["pred_not_popular", "pred_popular"]).to_csv(out / "metrics" / "confusion_matrix.csv")
    (out / "metrics" / "classification_report.json").write_text(json.dumps(
        classification_report(test.popular, test.prediction, output_dict=True, zero_division=0), indent=2), encoding="utf-8")
    results.to_csv(out / "metrics" / "classification.csv", index=False)
    all_predictions = test[["item_id", "popular"]].copy()
    for name, values in test_predictions.items():
        all_predictions[name] = values
    all_predictions.to_csv(out / "metrics" / "classification_all_predictions.csv", index=False)
    matrices = []
    for name, prediction in test_predictions.items():
        tn, fp, fn, tp = confusion_matrix(test.popular, prediction, labels=[0, 1]).ravel()
        matrices.append({"model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp})
    pd.DataFrame(matrices).to_csv(out / "metrics" / "all_confusion_matrices.csv", index=False)
    supervised_intervals(test, test_predictions, "classification", out)
    joblib.dump({"model": fitted.get(key), "name": key, "historical_threshold": 3.5},
                out / "models" / "classification.joblib")
    test[["item_id", "target_mean", "target_count", "popular", "prediction", "item_cluster"]].to_csv(
        out / "metrics" / "classification_predictions.csv", index=False)
    counts = {s: {"eligible_items": len(f), "popular_fraction": float(f.popular.mean()),
                  "represented_ratings": int(f.target_count.sum())} for s, f in frames.items()}
    return results, key, test, counts


def run_regression(splits, user_features, item_features, groups, out):
    frames = {s: rating_features(splits[s], user_features, item_features)
              for s in ["train", "validation", "test"]}
    train = frames["train"]
    variants = {
        "metadata_only": groups["item_metadata"],
        "item_only": groups["item"],
        "with_users": groups["item"] + groups["user"],
        "with_clusters": groups["item"] + groups["user"] + groups["reg_clusters"],
        "with_text": groups["item"] + groups["user"] + groups["reg_clusters"] + groups["text"],
    }
    factories = {
        "Ridge": [(str(alpha), lambda alpha=alpha: Ridge(alpha=alpha)) for alpha in [1, 20, 100]],
        "HistGradientBoosting": [(str(leaves), lambda leaves=leaves: HistGradientBoostingRegressor(
            max_iter=200, learning_rate=.06, max_leaf_nodes=leaves, l2_regularization=10,
            min_samples_leaf=40, early_stopping=False, random_state=SEED)) for leaves in [15, 31]],
    }
    fitted, timing, search_rows, candidates_by_key = {}, {}, [], {}
    for name, candidates in factories.items():
        for variant, columns in variants.items():
            best = None
            for parameter, factory in candidates:
                start = time.perf_counter()
                model = Pipeline([("prepare", preprocessing(train, columns)), ("model", factory())])
                model.fit(train, train.rating)
                duration = time.perf_counter() - start
                metrics = regression_metrics(frames["validation"].rating, np.clip(model.predict(frames["validation"]), 1, 5))
                search_rows.append({"model": name, "features": variant, "parameter": parameter,
                                    **metrics, "fit_seconds": duration})
                candidates_by_key[(name, variant, parameter)] = (model, duration)
                if best is None or metrics["rmse"] < best[0]:
                    best = (metrics["rmse"], model, duration, parameter)
            key = name + "/" + variant
            fitted[key], timing[key] = best[1], best[2]
        reference = min([r for r in search_rows if r["model"] == name and r["features"] == "with_users"],
                        key=lambda r: r["rmse"])["parameter"]
        for variant in variants:
            fitted[name + "/" + variant], timing[name + "/" + variant] = candidates_by_key[(name, variant, reference)]
        for row in search_rows:
            if row["model"] == name:
                row["selected_for_variant"] = row["parameter"] == reference
                row["tuning_reference"] = "with_users"
    fitted["Mean/item_only"] = Pipeline([("prepare", preprocessing(train, variants["item_only"])),
        ("model", DummyRegressor(strategy="mean"))]).fit(train, train.rating)
    timing["Mean/item_only"] = 0.0
    rows, test_predictions = [], {}
    for key, model in [*fitted.items(), ("HistoricalMean/item_only", None)]:
        name, variant = key.split("/")
        for split in ["validation", "test"]:
            frame = frames[split]
            pred = np.clip(model.predict(frame) if model is not None else frame.item_history_mean.to_numpy(), 1, 5)
            rows.append({"model": name, "features": variant, "split": split,
                         **regression_metrics(frame.rating, pred), "fit_seconds": timing.get(key, 0.0)})
            if split == "test":
                test_predictions[key] = pred
    pd.DataFrame(search_rows).to_csv(out / "metrics" / "regression_search.csv", index=False)
    results = pd.DataFrame(rows)
    selected = results[results.split == "validation"].sort_values(["rmse", "model", "features"]).iloc[0]
    key = selected.model + "/" + selected.features
    test = frames["test"].copy()
    test["prediction"] = test_predictions[key]
    test["absolute_error"] = (test.rating - test.prediction).abs()
    test["squared_error"] = (test.rating - test.prediction) ** 2
    results.to_csv(out / "metrics" / "regression.csv", index=False)
    all_predictions = test[["user_id", "item_id", "rating"]].copy()
    for name, values in test_predictions.items():
        all_predictions[name] = values
    all_predictions.to_csv(out / "metrics" / "regression_all_predictions.csv", index=False)
    supervised_intervals(test, test_predictions, "regression", out)
    joblib.dump({"model": fitted.get(key), "name": key}, out / "models" / "regression.joblib")
    test[["user_id", "item_id", "rating", "prediction", "user_cluster", "item_cluster"]].to_csv(
        out / "metrics" / "regression_predictions.csv", index=False)
    return results, key, test


def error_analysis(class_test, reg_test, rec_test, out):
    rows = []
    for task, frame in [("classification", class_test), ("regression", reg_test), ("recommender", rec_test)]:
        columns = [c for c in ["item_cluster", "user_cluster", "gender", "age_group", "history_group"] if c in frame]
        for column in columns:
            for group, g in frame.groupby(column, observed=True):
                row = {"task": task, "group_type": column, "group": str(group), "n": len(g)}
                if task == "classification":
                    row["error_rate"] = g.error.mean()
                else:
                    row.update(regression_metrics(g.rating, g.prediction))
                rows.append(row)
        for genre in GENRES:
            g = frame[frame[genre] == 1]
            if len(g) == 0:
                continue
            row = {"task": task, "group_type": "genre", "group": genre, "n": len(g)}
            if task == "classification":
                row["error_rate"] = g.error.mean()
            else:
                row.update(regression_metrics(g.rating, g.prediction))
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out / "metrics" / "error_analysis.csv", index=False)
    return result
