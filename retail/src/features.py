from __future__ import annotations

import pandas as pd


def build_customer_rfm(
    sales: pd.DataFrame,
    as_of: str | pd.Timestamp,
) -> pd.DataFrame:
    """Build customer-level RFM features using an explicit observation cutoff."""
    if sales.empty:
        return pd.DataFrame(
            columns=[
                "Customer ID", "RecencyDays", "Frequency", "Monetary",
                "AvgOrderValue", "TotalQuantity",
            ]
        )

    cutoff = pd.Timestamp(as_of)
    latest = sales["InvoiceDate"].max()
    if pd.isna(latest) or latest > cutoff:
        raise ValueError("as_of must be on or after every transaction in sales.")

    grouped = sales.groupby("Customer ID", dropna=True).agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        TotalQuantity=("Quantity", "sum"),
    )
    grouped["RecencyDays"] = (
        cutoff - grouped["LastPurchase"]
    ).dt.total_seconds() / 86400
    order_counts = sales.groupby("Customer ID")["Invoice"].nunique()
    grouped["AvgOrderValue"] = grouped["Monetary"] / order_counts
    result = grouped.drop(columns=["LastPurchase"]).reset_index()
    result["RecencyDays"] = result["RecencyDays"].astype(float)
    return result[
        [
            "Customer ID", "RecencyDays", "Frequency", "Monetary",
            "AvgOrderValue", "TotalQuantity",
        ]
    ].sort_values("Customer ID", ignore_index=True)
