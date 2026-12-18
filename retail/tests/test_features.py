import pandas as pd
import pytest

from retail.src.features import build_customer_rfm


def test_rfm_features_are_aggregated_at_customer_level():
    sales = pd.DataFrame({
        "Customer ID": ["10", "10", "10", "20"],
        "Invoice": ["A", "A", "B", "C"],
        "InvoiceDate": pd.to_datetime([
            "2010-01-01", "2010-01-01", "2010-01-11", "2010-01-05"
        ]),
        "Revenue": [10.0, 5.0, 20.0, 8.0],
        "Quantity": [1, 1, 2, 1],
    })
    result = build_customer_rfm(sales, as_of="2010-01-21")
    customer = result.set_index("Customer ID").loc["10"]
    assert customer["RecencyDays"] == 10
    assert customer["Frequency"] == 2
    assert customer["Monetary"] == 35.0
    assert customer["AvgOrderValue"] == 17.5
    assert customer["TotalQuantity"] == 4


def test_rfm_rejects_transactions_after_cutoff():
    sales = pd.DataFrame({
        "Customer ID": ["10"],
        "Invoice": ["A"],
        "InvoiceDate": pd.to_datetime(["2010-01-02"]),
        "Revenue": [10.0],
        "Quantity": [1],
    })
    with pytest.raises(ValueError):
        build_customer_rfm(sales, as_of="2010-01-01")
