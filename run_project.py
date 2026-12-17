"""Run all experiments and generate the Persian coursework report."""
from __future__ import annotations

# Keep numerical libraries from oversubscribing small fits on many-core machines.
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.data import download_and_load, make_features, per_user_temporal_split, temporal_split
from src.recommenders import run_recommenders
from src.reporting import build_report
from src.supervised import error_analysis, run_classification, run_regression


def main():
    start = time.perf_counter()
    root = Path(__file__).resolve().parent
    out = root / "outputs"
    for folder in ["metrics", "figures", "artifacts", "models"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    print("1/7: Loading and validating data", flush=True)
    ratings, users, items, audit = download_and_load(root)
    splits = temporal_split(ratings)
    for name, frame in splits.items():
        frame[["user_id", "item_id", "timestamp"]].to_csv(out / "artifacts" / (name + "_pairs.csv"), index=False)
    (out / "artifacts" / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("2/7: Historical features, robust user/item clustering and title TF-IDF", flush=True)
    user_features, item_features, groups, metadata = make_features(splits["history"], users, items, out)
    print("3/7: Product classification, validation search and paired uncertainty", flush=True)
    classification, class_key, class_test, class_counts = run_classification(splits, item_features, groups, out)
    print("4/7: Rating regression, controlled ablations and paired uncertainty", flush=True)
    regression, reg_key, reg_test = run_regression(splits, user_features, item_features, groups, out)
    print("5/7: Global time evaluation, collaborative filtering and ALS", flush=True)
    recommenders, rec_info, rec_test, recommendations = run_recommenders(
        splits, users, items, user_features, item_features, out)
    reg_test["age_group"] = pd.cut(reg_test.age, [0, 18, 30, 45, 120], labels=["<=18", "19-30", "31-45", ">45"])
    errors = error_analysis(class_test, reg_test, rec_test, out)
    print("6/7: Independent per-user temporal evaluation for known users", flush=True)
    warm_out = out / "warm"
    for folder in ["metrics", "figures", "artifacts", "models"]:
        (warm_out / folder).mkdir(parents=True, exist_ok=True)
    warm_splits = per_user_temporal_split(ratings)
    for name, frame in warm_splits.items():
        frame[["user_id", "item_id", "timestamp"]].to_csv(warm_out / "artifacts" / (name + "_pairs.csv"), index=False)
    warm_users, warm_items, _, _ = make_features(warm_splits["train"], users, items, warm_out)
    warm_results, warm_info, warm_test, warm_recommendations = run_recommenders(
        warm_splits, users, items, warm_users, warm_items, warm_out, protocol="warm")
    error_analysis(class_test.iloc[:0], reg_test.iloc[:0], warm_test, warm_out)
    print("7/7: Figures, revised Persian report and executable notebook", flush=True)
    selected = build_report(root, ratings, users, items, splits, audit, metadata, classification,
                            class_key, class_counts, regression, reg_key, recommenders, rec_info,
                            recommendations, errors, warm_results, warm_info, warm_recommendations)
    environment = {"python": sys.version, "platform": platform.platform(),
                   "utc_created": datetime.now(timezone.utc).isoformat(),
                   "elapsed_seconds": time.perf_counter() - start,
                   "packages": {p: version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "nbformat", "markdown"]}}
    (out / "artifacts" / "run_environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(json.dumps(selected, indent=2), flush=True)
    print(f"Completed in {environment['elapsed_seconds']:.1f}s. Report: {out / 'report_fa.html'}", flush=True)


if __name__ == "__main__":
    main()
