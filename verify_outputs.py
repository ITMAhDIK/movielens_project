"""Recompute metrics, temporal boundaries, and saved recommendation snapshots."""
from pathlib import Path
import json

import joblib
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, root_mean_squared_error

from recommend import recommend
from src.data import download_and_load, popularity_data, rating_features
from src.recommenders import available_catalog, ranking_metrics, seen_mask


def verify_splits(out, warm=False):
    names = ["train", "validation", "test"] if warm else ["history", "train", "validation", "test"]
    splits = {name: pd.read_csv(out / "artifacts" / (name + "_pairs.csv")) for name in names}
    assert sum(map(len, splits.values())) == 100_000
    assert len(pd.concat(splits.values()).drop_duplicates(["user_id", "item_id"])) == 100_000
    if warm:
        for user in range(1, 944):
            for left, right in zip(list(splits.values())[:-1], list(splits.values())[1:]):
                assert left.loc[left.user_id == user, "timestamp"].max() < right.loc[right.user_id == user, "timestamp"].min()
        history = splits["train"]
    else:
        for left, right in zip(list(splits.values())[:-1], list(splits.values())[1:]):
            assert left.timestamp.max() < right.timestamp.min()
        history = splits["history"]
    features = pd.read_csv(out / "artifacts" / "user_features.csv").set_index("user_id")
    counts = history.groupby("user_id").size().reindex(features.index).fillna(0)
    np.testing.assert_allclose(np.expm1(features.user_history_log_count), counts, atol=1e-9)
    item_features = pd.read_csv(out / "artifacts" / "item_features.csv").set_index("item_id")
    icount = history.groupby("item_id").size().reindex(item_features.index).fillna(0)
    np.testing.assert_allclose(np.expm1(item_features.item_history_log_count), icount, atol=1e-9)
    clusters = pd.read_csv(out / "metrics" / "clustering.csv")
    chosen = clusters[clusters.selected]
    assert len(chosen) == 3 and chosen.acceptable_size.all()
    assert (chosen.min_cluster_size >= chosen.required_min_size).all()
    return splits


def verify_supervised(root, out, ratings):
    selected = json.loads((out / "metrics" / "selected_models.json").read_text(encoding="utf-8"))
    for task, metric, maximize, target in [("classification", "f1_macro", True, "popular"),
                                           ("regression", "rmse", False, "rating")]:
        table = pd.read_csv(out / "metrics" / (task + ".csv"))
        predictions = pd.read_csv(out / "metrics" / (task + "_all_predictions.csv"))
        validation = table[table.split == "validation"]
        chosen = validation[(validation.model + "/" + validation.features) == selected[task]].iloc[0]
        assert np.isclose(chosen[metric], validation[metric].max() if maximize else validation[metric].min())
        for _, row in table[table.split == "test"].iterrows():
            key = row.model + "/" + row.features
            pred = predictions[key]
            expected = f1_score(predictions.popular, pred, average="macro") if task == "classification" else root_mean_squared_error(predictions.rating, pred)
            assert np.isclose(expected, row[metric])
            if task == "regression":
                assert pred.between(1, 5).all()
        search = pd.read_csv(out / "metrics" / (task + "_search.csv"))
        # Same chosen parameter in every ablation of each model family.
        for _, group in search[search.selected_for_variant].groupby("model"):
            assert group.parameter.nunique() == 1 and group.features.nunique() == 5
        ci = pd.read_csv(out / "metrics" / (task + "_uncertainty.csv"))
        assert (ci.ci_low <= ci.ci_high).all() and (ci.bootstrap_repetitions == 1000).all()
    cp = pd.read_csv(out / "metrics" / "classification_predictions.csv")
    matrix = pd.read_csv(out / "metrics" / "confusion_matrix.csv", index_col=0).to_numpy()
    np.testing.assert_array_equal(matrix, confusion_matrix(cp.popular, cp.prediction, labels=[0, 1]))

    user_features = pd.read_csv(out / "artifacts" / "user_features.csv", dtype={"user_cluster": str}).set_index("user_id")
    item_features = pd.read_csv(out / "artifacts" / "item_features.csv",
                               dtype={"item_cluster": str, "item_text_cluster": str}).set_index("item_id")
    pairs = pd.read_csv(out / "artifacts" / "test_pairs.csv")
    test = pairs.merge(ratings, on=["user_id", "item_id", "timestamp"], validate="one_to_one")
    for task in ["classification", "regression"]:
        saved = joblib.load(out / "models" / (task + ".joblib"))
        if task == "classification":
            frame = popularity_data(test, item_features)
            calculated = saved["model"].predict(frame) if saved["model"] is not None else frame.item_history_mean.gt(3.5)
            expected = pd.read_csv(out / "metrics" / "classification_predictions.csv").prediction
            np.testing.assert_array_equal(calculated, expected)
        else:
            frame = rating_features(test, user_features, item_features)
            calculated = np.clip(saved["model"].predict(frame) if saved["model"] is not None else frame.item_history_mean, 1, 5)
            expected = pd.read_csv(out / "metrics" / "regression_predictions.csv").prediction
            np.testing.assert_allclose(calculated, expected, atol=1e-10)


def verify_recommenders(root, out, protocol, ratings, items, splits):
    selected = json.loads((out / "metrics" / "selected_models.json").read_text(encoding="utf-8"))
    table = pd.read_csv(out / "metrics" / "recommenders.csv")
    predictions = pd.read_csv(out / "metrics" / "recommender_all_predictions.csv")
    all_users = pd.read_csv(out / "metrics" / "ranking_all_users.csv")
    validation = table[table.split == "validation"]
    best_rating = validation[~validation.restricted_candidates & validation.model.ne("MostPopular")].sort_values(["rmse", "model"]).iloc[0].model
    best_rank = validation.sort_values(["recall_at_5", "precision_at_5", "model"], ascending=[False, False, True]).iloc[0].model
    assert selected["rating_best"] == best_rating and selected["ranking_best"] == best_rank
    for _, row in table[table.split == "test"].iterrows():
        assert np.isclose(row.rmse, root_mean_squared_error(predictions.rating, predictions[row.model]))
        assert predictions[row.model].between(1, 5).all()
        users = all_users[all_users.model == row.model]
        for metric in ["precision_at_5", "recall_at_5", "ndcg_at_5"]:
            assert np.isclose(users[metric].mean(), row[metric])
        np.testing.assert_allclose(users.hits / 5, users.precision_at_5)
        np.testing.assert_allclose(users.hits / users.relevant_items, users.recall_at_5)
    pairs = splits["test"]
    test = pairs.merge(ratings, on=["user_id", "item_id", "timestamp"], validate="one_to_one")
    with np.load(out / "models" / "recommendation_snapshot.npz") as snapshot:
        seen_ratings = pd.concat([f for name, f in splits.items() if name != "test"])
        np.testing.assert_array_equal(snapshot["seen"], seen_mask(seen_ratings, 943, 1682))
        if protocol == "global":
            fit = pd.concat([splits["history"], splits["train"]])
            catalog = available_catalog(items, fit, int(test.timestamp.min()))
        else:
            catalog = np.ones((1, 1682), bool)
        np.testing.assert_array_equal(snapshot["catalog"], np.broadcast_to(catalog, (943, 1682)))
        metrics, users = ranking_metrics(snapshot["ranking_scores"], test, snapshot["seen"],
                                         allowed=snapshot["allowed"], catalog=snapshot["catalog"])
        chosen = table[(table.split == "test") & (table.model == best_rank)].iloc[0]
        for metric in ["precision_at_5", "recall_at_5", "ndcg_at_5", "catalog_coverage", "excluded_unavailable_relevant"]:
            assert np.isclose(metrics[metric], chosen[metric])
        # Every model shares the same relevant-item universe, even with restrictions.
        expected = users.set_index("user_id").relevant_items.sort_index()
        for _, group in all_users.groupby("model"):
            actual = group.set_index("user_id").relevant_items.sort_index()
            pd.testing.assert_series_equal(actual, expected, check_names=False)
        sample = int(selected["sample_user"])
        recommendations = recommend(sample, protocol=protocol, root=root)
        saved = pd.read_csv(out / "recommendations.csv")
        assert len(recommendations) == 5 and recommendations.item_id.nunique() == 5
        np.testing.assert_array_equal(recommendations.item_id, saved.item_id)
        ids = recommendations.item_id.to_numpy() - 1
        assert not snapshot["seen"][sample - 1, ids].any()
        assert snapshot["allowed"][sample - 1, ids].all()
    if protocol == "warm":
        assert selected["cold_test_user_fraction"] == 0


def main():
    root = Path(__file__).resolve().parent
    out = root / "outputs"
    ratings, _, items, _ = download_and_load(root)
    splits = verify_splits(out)
    warm_splits = verify_splits(out / "warm", warm=True)
    verify_supervised(root, out, ratings)
    verify_recommenders(root, out, "global", ratings, items, splits)
    verify_recommenders(root, out / "warm", "warm", ratings, items, warm_splits)
    notebook = nbformat.read(out / "project.ipynb", as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    executed = all(cell.execution_count is not None for cell in code_cells)
    assert not any(output.output_type == "error" for cell in code_cells for output in cell.outputs)
    report = (out / "report_fa.html").read_text(encoding="utf-8")
    assert 'dir="rtl"' in report and report.count("data:image/png;base64,") == 7
    result = {"status": "passed", "notebook_all_cells_executed": executed,
              "checks": ["100000 unique pairs in each protocol",
                         "strict global and within-user timestamp boundaries",
                         "history/train-only feature counts and nondegenerate selected clusters",
                         "all supervised metrics recomputed and identical tuning parameters across ablations",
                         "reloaded supervised models reproduce test predictions",
                         "all recommender RMSE and per-user ranking averages recomputed",
                         "saved snapshot reproduces ranking with correct availability and coverage",
                         "cluster restrictions preserve full eligible-relevance denominator",
                         "five unseen allowed recommendations reproduced by CLI API",
                         "warm evaluation contains no users without training history",
                         "valid executable notebook and standalone Persian report"]}
    (out / "artifacts" / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
