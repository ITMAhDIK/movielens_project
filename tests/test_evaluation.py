"""Small, hand-computable checks for the consequential evaluation logic."""
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.data import clustering_matrix, per_user_temporal_split, popularity_data, temporal_split
from src.recommenders import als_scores, available_catalog, cluster_candidates, fit_bias, ranking_metrics, top_k
from src.statistics import interval


class EvaluationTests(unittest.TestCase):
    def test_temporal_boundaries_do_not_split_timestamp_ties(self):
        frame = pd.DataFrame({"user_id": np.arange(100), "item_id": 1,
                              "rating": 4, "timestamp": np.repeat(np.arange(25), 4)})
        splits = list(temporal_split(frame).values())
        self.assertEqual(sum(map(len, splits)), 100)
        for left, right in zip(splits[:-1], splits[1:]):
            self.assertLess(left.timestamp.max(), right.timestamp.min())

    def test_ranking_uses_fixed_k_and_all_relevant_items(self):
        scores = np.array([[100, 9, 8, 7, 6, 5, 4, 3], [8, 7, 6, 5, 4, 3, 2, 1]], float)
        seen = np.zeros_like(scores, bool)
        seen[0, 0] = True
        # User 1: items 2 and 8 relevant, one hit in top five. User 2 has no positives.
        frame = pd.DataFrame({"user_id": [1, 1, 2], "item_id": [2, 8, 2], "rating": [4, 5, 2]})
        metrics, _ = ranking_metrics(scores, frame, seen)
        self.assertAlmostEqual(metrics["precision_at_5"], 1 / 5)
        self.assertAlmostEqual(metrics["recall_at_5"], 1 / 2)
        self.assertEqual(metrics["ranking_users"], 1)
        allowed = np.zeros_like(seen)
        allowed[0, 1] = True
        restricted, details = ranking_metrics(scores, frame, seen, allowed=allowed)
        self.assertAlmostEqual(restricted["recall_at_5"], 1 / 2)
        self.assertAlmostEqual(restricted["precision_at_5"], 1 / 5)
        self.assertEqual(details.recommended_items.iloc[0], 1)

    def test_seen_relevant_item_is_excluded_from_recall_denominator(self):
        scores = np.array([[10, 9, 8, 7, 6, 5]], float)
        seen = np.array([[True, False, False, False, False, False]])
        frame = pd.DataFrame({"user_id": [1, 1], "item_id": [1, 2], "rating": [5, 4]})
        metrics, _ = ranking_metrics(scores, frame, seen)
        self.assertAlmostEqual(metrics["recall_at_5"], 1.0)

    def test_ties_are_deterministic_and_seen_items_never_return_as_valid(self):
        scores = np.ones((1, 6))
        seen = np.array([[True, False, False, True, False, True]])
        ids, valid = top_k(scores, seen)
        self.assertEqual(ids[valid].tolist(), [1, 2, 4])

    def test_popularity_label_is_strict_and_requires_five_ratings(self):
        frame = pd.DataFrame({"item_id": [1] * 6 + [2] * 5 + [3] * 4,
                              "rating": [3, 4] * 3 + [4] * 5 + [5] * 4})
        features = pd.DataFrame({"year": [1990, 1991, 1992]}, index=[1, 2, 3])
        features.index.name = "item_id"
        result = popularity_data(frame, features).set_index("item_id")
        self.assertEqual(result.popular.to_dict(), {1: 0, 2: 1})

    def test_cold_entities_have_no_learned_bias_or_factors(self):
        frame = pd.DataFrame({"user_id": [1, 1, 2, 2], "item_id": [1, 2, 1, 2],
                              "rating": [5, 3, 4, 2]})
        baseline, mu, u, i, values = fit_bias(frame, 3, 3)
        self.assertAlmostEqual(baseline[2, 2], mu)
        residual = csr_matrix((values, (u, i)), shape=(3, 3))
        matrix = als_scores(residual, baseline, rank=2, iterations=3)
        np.testing.assert_allclose(matrix[2], baseline[2])
        np.testing.assert_allclose(matrix[:, 2], baseline[:, 2])
        self.assertTrue(np.isfinite(matrix).all())

    def test_per_user_split_preserves_all_pairs_and_timestamp_groups(self):
        frame = pd.DataFrame({"user_id": np.repeat([1, 2], 20), "item_id": list(range(20)) * 2,
                              "rating": 4, "timestamp": list(np.repeat(np.arange(10), 2)) * 2})
        splits = per_user_temporal_split(frame)
        self.assertEqual(sum(map(len, splits.values())), len(frame))
        self.assertEqual(len(pd.concat(splits.values()).drop_duplicates(["user_id", "item_id"])), len(frame))
        for user in [1, 2]:
            ranges = [f.loc[f.user_id == user, "timestamp"] for f in splits.values()]
            self.assertTrue(all(len(r) > 0 for r in ranges))
            for left, right in zip(ranges[:-1], ranges[1:]):
                self.assertLess(left.max(), right.min())

    def test_availability_uses_date_or_earlier_observation(self):
        items = pd.DataFrame({"item_id": [1, 2, 3, 4], "release_timestamp": [5, 50, np.nan, np.nan]})
        observations = pd.DataFrame({"item_id": [2, 3, 4], "timestamp": [8, 9, 60]})
        self.assertEqual(available_catalog(items, observations, 10).tolist(), [[True, True, True, False]])

    def test_cluster_restriction_never_selects_unobserved_preferences(self):
        fit = pd.DataFrame({"user_id": [1], "item_id": [1], "rating": [1]})
        allowed = cluster_candidates(fit, [0, 1, 2], n_users=2, top_clusters=2)
        self.assertEqual(allowed[0].tolist(), [True, False, False])
        self.assertTrue(allowed[1].all())

    def test_catalog_removes_unavailable_positives_but_cluster_does_not(self):
        scores = np.array([[9, 8, 7, 6, 5, 4]], float)
        seen = np.zeros_like(scores, bool)
        frame = pd.DataFrame({"user_id": [1, 1, 1], "item_id": [1, 2, 6], "rating": [5, 5, 5]})
        catalog = np.array([[True, True, True, True, True, False]])
        allowed = np.array([[True, False, False, False, False, False]])
        metrics, details = ranking_metrics(scores, frame, seen, catalog=catalog, allowed=allowed)
        self.assertEqual(metrics["excluded_unavailable_relevant"], 1)
        self.assertEqual(details.relevant_items.iloc[0], 2)
        self.assertAlmostEqual(metrics["recall_at_5"], .5)
        self.assertAlmostEqual(metrics["precision_at_5"], .2)

    def test_coverage_uses_evaluated_users_only(self):
        scores = np.array([[9, 8, 7, 6, 5, 4], [4, 5, 6, 7, 8, 9]], float)
        seen = np.zeros_like(scores, bool)
        frame = pd.DataFrame({"user_id": [1], "item_id": [1], "rating": [5]})
        metrics, _ = ranking_metrics(scores, frame, seen)
        self.assertAlmostEqual(metrics["catalog_coverage"], 5 / 6)

    def test_binary_clustering_scale_does_not_blow_up_rare_indicators(self):
        frame = pd.DataFrame({"age": [20, 30, 40, 50], "common": [0, 1, 0, 1], "rare": [0, 0, 0, 1]})
        values = clustering_matrix(frame, np.ones(4, bool))
        self.assertAlmostEqual(values[1, 1], values[3, 2])
        self.assertTrue(np.isfinite(values).all())

    def test_paired_bootstrap_of_identical_predictions_is_zero(self):
        contributions = np.array([[1., 2.], [4., 3.], [9., 4.]])
        result = interval(contributions, "rmse", paired=contributions, repetitions=200)
        self.assertEqual(result["estimate"], 0)
        self.assertEqual(result["ci_low"], 0)
        self.assertEqual(result["ci_high"], 0)
        absolute = interval(contributions, "rmse", repetitions=200)
        self.assertAlmostEqual(absolute["estimate"], np.sqrt(14 / 9))


if __name__ == "__main__":
    unittest.main()
