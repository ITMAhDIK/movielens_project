from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from retail.src.features import build_customer_rfm


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def customer_segmentation(sales: pd.DataFrame) -> dict:
    cutoff = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = build_customer_rfm(sales, cutoff)
    if len(rfm) < 3:
        return {"status": "insufficient_data", "customers": int(len(rfm)), "clusters": []}
    cols = ["RecencyDays", "Frequency", "Monetary", "AvgOrderValue", "TotalQuantity"]
    matrix = rfm[cols].astype(float).copy()
    for col in ["Frequency", "Monetary", "AvgOrderValue", "TotalQuantity"]:
        matrix[col] = np.log1p(matrix[col].clip(lower=0))
    matrix = matrix.replace([np.inf, -np.inf], np.nan).fillna(0)
    scaled = StandardScaler().fit_transform(matrix)
    candidates = []
    for k in range(2, min(7, len(rfm))):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels, sample_size=min(2000, len(rfm)), random_state=42)
        candidates.append((float(score), k, labels, model))
    if not candidates:
        return {"status": "insufficient_data", "customers": int(len(rfm)), "clusters": []}
    score, best_k, labels, _ = max(candidates, key=lambda x: x[0])
    rfm["Cluster"] = labels
    profiles = rfm.groupby("Cluster").agg(
        Customers=("Customer ID", "size"),
        AvgRecencyDays=("RecencyDays", "mean"),
        AvgFrequency=("Frequency", "mean"),
        AvgMonetaryGBP=("Monetary", "mean"),
        MedianMonetaryGBP=("Monetary", "median"),
    ).reset_index()
    names = []
    for _, row in profiles.iterrows():
        if row["AvgMonetaryGBP"] >= profiles["AvgMonetaryGBP"].quantile(.75) and row["AvgFrequency"] >= profiles["AvgFrequency"].median():
            name = "High-value loyal"
        elif row["AvgRecencyDays"] >= profiles["AvgRecencyDays"].quantile(.75):
            name = "At-risk / inactive"
        elif row["AvgFrequency"] <= profiles["AvgFrequency"].median():
            name = "New / occasional"
        else:
            name = "Regular customers"
        names.append(name)
    profiles["Segment"] = names
    return {
        "status": "ok", "customers": int(len(rfm)), "selected_k": int(best_k),
        "silhouette": score,
        "candidate_scores": [{"k": int(k), "silhouette": float(s)} for s, k, _, _ in candidates],
        "clusters": _json_safe(profiles.to_dict(orient="records")),
    }


def _temporal_examples(sales: pd.DataFrame, cutoffs: list[pd.Timestamp], horizon_days: int = 90):
    feature_cols = ["RecencyDays", "Frequency", "Monetary", "AvgOrderValue", "TotalQuantity"]
    rows = []
    for cutoff in cutoffs:
        history = sales.loc[sales["InvoiceDate"] < cutoff]
        future = sales.loc[
            (sales["InvoiceDate"] >= cutoff)
            & (sales["InvoiceDate"] < cutoff + pd.Timedelta(days=horizon_days))
        ]
        if history.empty:
            continue
        features = build_customer_rfm(history, as_of=cutoff)
        if features.empty:
            continue
        labels = future.groupby("Customer ID").agg(
            FutureInvoices=("Invoice", "nunique"), FutureRevenue=("Revenue", "sum")
        )
        features["Customer ID"] = features["Customer ID"].astype(str)
        labels.index = labels.index.astype(str)
        features = features.set_index("Customer ID")
        features["RepeatPurchase"] = features.index.isin(labels.index).astype(int)
        features["FutureRevenue"] = labels["FutureRevenue"].reindex(features.index).fillna(0.0)
        features["Cutoff"] = cutoff.strftime("%Y-%m-%d")
        rows.append(features.reset_index())
    if not rows:
        return pd.DataFrame(columns=["Customer ID", *feature_cols, "RepeatPurchase", "FutureRevenue", "Cutoff"])
    return pd.concat(rows, ignore_index=True)


def temporal_prediction(sales: pd.DataFrame) -> dict:
    last_date = sales["InvoiceDate"].max().normalize()
    test_cutoff = pd.Timestamp("2011-06-01")
    horizon = 90
    if test_cutoff + pd.Timedelta(days=horizon) > last_date + pd.Timedelta(days=1):
        test_cutoff = (last_date - pd.Timedelta(days=horizon)).normalize()
    train_cutoffs = list(pd.date_range("2010-06-01", "2011-02-01", freq="MS"))
    train_cutoffs = [c for c in train_cutoffs if c + pd.Timedelta(days=horizon) <= test_cutoff]
    all_cutoffs = train_cutoffs + [test_cutoff]
    examples = _temporal_examples(sales, all_cutoffs, horizon)
    if examples.empty or examples["Cutoff"].nunique() < 2:
        return {"status": "insufficient_temporal_coverage"}
    train = examples.loc[examples["Cutoff"].isin([c.strftime("%Y-%m-%d") for c in train_cutoffs])]
    test = examples.loc[examples["Cutoff"] == test_cutoff.strftime("%Y-%m-%d")]
    feature_cols = ["RecencyDays", "Frequency", "Monetary", "AvgOrderValue", "TotalQuantity"]
    if len(train) < 30 or len(test) < 10:
        return {"status": "insufficient_examples", "train_rows": int(len(train)), "test_rows": int(len(test))}
    X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    y_train = train["RepeatPurchase"].astype(int)
    y_test = test["RepeatPurchase"].astype(int)
    classifier = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=4, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    classifier.fit(X_train, y_train)
    probabilities = classifier.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    classification = {
        "status": "ok", "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_cutoffs": sorted(train["Cutoff"].unique().tolist()),
        "test_cutoff": test_cutoff.strftime("%Y-%m-%d"), "label_horizon_days": horizon,
        "positive_rate": float(y_test.mean()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)) if y_test.nunique() > 1 else None,
        "baseline_accuracy": float(max(y_test.mean(), 1-y_test.mean())),
        "feature_importance": [
            {"feature": name, "importance": float(value)}
            for name, value in sorted(zip(feature_cols, classifier.feature_importances_), key=lambda x: x[1], reverse=True)
        ],
    }
    regressor = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=4, random_state=42, n_jobs=-1,
    )
    regressor.fit(X_train, train["FutureRevenue"].astype(float))
    revenue_pred = np.maximum(0, regressor.predict(X_test))
    revenue_true = test["FutureRevenue"].astype(float).to_numpy()
    regression = {
        "status": "ok", "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_cutoff": test_cutoff.strftime("%Y-%m-%d"), "label_horizon_days": horizon,
        "mae_gbp": float(mean_absolute_error(revenue_true, revenue_pred)),
        "rmse_gbp": float(np.sqrt(mean_squared_error(revenue_true, revenue_pred))),
        "r2": float(r2_score(revenue_true, revenue_pred)) if len(revenue_true) > 1 else None,
        "baseline_mae_gbp": float(mean_absolute_error(revenue_true, np.full_like(revenue_true, train["FutureRevenue"].mean()))),
    }
    return {"classification": classification, "regression": regression}


def basket_analysis(sales: pd.DataFrame, top_n_products: int = 80) -> dict:
    invoice_counts = sales.groupby("StockCode")["Invoice"].nunique().sort_values(ascending=False)
    products = invoice_counts.head(top_n_products).index.astype(str).tolist()
    subset = sales.loc[sales["StockCode"].astype(str).isin(products)]
    baskets = subset.groupby("Invoice")["StockCode"].apply(lambda x: sorted(set(x.astype(str))))
    baskets = baskets[baskets.map(len) >= 2]
    if len(baskets) < 20:
        return {"status": "insufficient_baskets", "baskets": int(len(baskets)), "rules": []}
    encoder = TransactionEncoder()
    encoded = encoder.fit(baskets.tolist()).transform(baskets.tolist(), sparse=True)
    basket_df = pd.DataFrame.sparse.from_spmatrix(encoded, columns=encoder.columns_)
    frequent = fpgrowth(basket_df, min_support=0.003, use_colnames=True, max_len=3)
    if frequent.empty:
        return {"status": "no_frequent_itemsets", "baskets": int(len(baskets)), "rules": []}
    rules = association_rules(frequent, metric="confidence", min_threshold=0.15)
    if rules.empty:
        return {"status": "no_rules", "baskets": int(len(baskets)), "frequent_itemsets": int(len(frequent)), "rules": []}
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False).head(30)
    output = []
    for _, row in rules.iterrows():
        output.append({
            "antecedents": sorted(map(str, row["antecedents"])),
            "consequents": sorted(map(str, row["consequents"])),
            "support": float(row["support"]), "confidence": float(row["confidence"]),
            "lift": float(row["lift"]),
        })
    return {"status": "ok", "baskets": int(len(baskets)), "product_universe": int(len(products)),
            "frequent_itemsets": int(len(frequent)), "rules": output}


def product_recommendations(sales: pd.DataFrame, top_n_products: int = 60) -> dict:
    popular = sales.groupby("StockCode")["Invoice"].nunique().sort_values(ascending=False).head(top_n_products)
    codes = popular.index.astype(str).tolist()
    subset = sales.loc[sales["StockCode"].astype(str).isin(codes)]
    basket_groups = subset.groupby("Invoice")["StockCode"].apply(lambda x: sorted(set(x.astype(str))))
    matrix = np.zeros((len(basket_groups), len(codes)), dtype=np.int32)
    positions = {code: i for i, code in enumerate(codes)}
    for row_i, basket in enumerate(basket_groups):
        for code in basket:
            matrix[row_i, positions[code]] = 1
    co = matrix.T @ matrix
    labels = (sales.dropna(subset=["Description"]).groupby("StockCode")["Description"]
              .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else str(x.iloc[0])))
    items = []
    for i, code in enumerate(codes):
        candidates = [(codes[j], int(co[i, j])) for j in range(len(codes)) if j != i and co[i, j] > 0]
        candidates.sort(key=lambda x: x[1], reverse=True)
        items.append({
            "stock_code": code, "description": str(labels.get(code, code)),
            "invoice_count": int(popular.iloc[i]),
            "recommendations": [
                {"stock_code": other, "description": str(labels.get(other, other)), "co_invoices": count}
                for other, count in candidates[:5]
            ],
        })
    return {"status": "ok", "method": "invoice-level co-purchase frequency",
            "catalogue_size": len(items), "items": items}


def run_modeling(sales: pd.DataFrame, output_path: str | Path) -> dict:
    result = {
        "segmentation": customer_segmentation(sales),
        "prediction": temporal_prediction(sales),
        "basket": basket_analysis(sales),
        "recommendations": product_recommendations(sales),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(_json_safe(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result
