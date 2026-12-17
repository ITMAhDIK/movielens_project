"""Recommend unseen movies from a validated evaluation snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import GENRES
from src.recommenders import top_k


def recommend(user_id, k=5, protocol="warm", root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parent
    out = root / "outputs" / "warm" if protocol == "warm" else root / "outputs"
    snapshot_path = out / "models" / "recommendation_snapshot.npz"
    if not snapshot_path.exists():
        raise ValueError("Run python run_project.py first to create model snapshots")
    with np.load(snapshot_path) as snapshot:
        n_users, n_items = snapshot["ranking_scores"].shape
        if not 1 <= user_id <= n_users:
            raise ValueError(f"user-id must be between 1 and {n_users}")
        if not 1 <= k <= n_items:
            raise ValueError(f"k must be between 1 and {n_items}")
        u = user_id - 1
        selected, valid = top_k(snapshot["ranking_scores"][u:u + 1], snapshot["seen"][u:u + 1],
                                k, snapshot["allowed"][u:u + 1])
        ids = selected[0, valid[0]]
        ratings = np.clip(snapshot["rating_scores"][u, ids], 1, 5)
        scores = snapshot["ranking_scores"][u, ids]
    movies = pd.read_csv(out / "models" / "movies.csv").set_index("item_id")
    result = movies.loc[ids + 1].reset_index()
    result["genres"] = result[GENRES].apply(lambda r: ", ".join(r.index[r == 1]), axis=1)
    result["rank"] = np.arange(1, len(result) + 1)
    result["predicted_rating"], result["ranking_score"] = ratings, scores
    result["user_id"] = user_id
    return result[["user_id", "rank", "item_id", "title", "genres", "predicted_rating", "ranking_score"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--protocol", choices=["global", "warm"], default="warm")
    parser.add_argument("--output", type=Path, help="Optional CSV output path")
    args = parser.parse_args()
    try:
        result = recommend(args.user_id, args.k, args.protocol)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        result.to_csv(args.output, index=False, encoding="utf-8-sig")
    # ASCII escaping keeps JSON usable on Windows consoles with legacy encodings.
    print(json.dumps({"protocol": args.protocol, "snapshot": "test-window boundary; validation-selected model",
                      "recommendations": result.to_dict("records")}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
