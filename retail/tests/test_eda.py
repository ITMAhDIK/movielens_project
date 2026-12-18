import pandas as pd
from retail.src.data import prepare_sales_lines, prepare_transaction_sales
from retail.src.eda import run_eda

def fixture_data():
    return pd.DataFrame({
        "Invoice": ["100", "100", "101", "C102", "103", "104"],
        "StockCode": ["A", "B", "A", "A", "C", "D"],
        "Description": ["alpha", "beta", "alpha", "alpha", "gamma", "delta"],
        "Quantity": [2, 1, 3, -1, 2, 1],
        "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-01", "2010-02-01", "2010-02-02", "2010-03-01", "2010-03-02"]),
        "Price": [5.0, 3.0, 5.0, 5.0, 4.0, 2.0],
        "Customer ID": [1.0, 1.0, 2.0, 1.0, None, 2.0],
        "Country": ["UK", "UK", "France", "UK", "Germany", "France"],
        "SourceSheet": ["test"] * 6,
    })

def test_transaction_view_keeps_unknown_customer_but_modeling_view_does_not():
    tx = prepare_transaction_sales(fixture_data())
    model = prepare_sales_lines(fixture_data())
    assert len(tx) == 5
    assert tx["Customer ID"].isna().sum() == 1
    assert len(model) == 4
    assert model["Customer ID"].isna().sum() == 0

def test_eda_writes_report_tables_and_figures(tmp_path):
    summary = run_eda(fixture_data(), tmp_path)
    assert summary["sales_invoices"] == 4
    assert summary["sales_customers_identified"] == 2
    assert (tmp_path / "EDA_REPORT.md").exists()
    assert (tmp_path / "tables/monthly_sales.csv").exists()
    assert (tmp_path / "tables/customer_rfm.csv").exists()
    assert (tmp_path / "figures/monthly_revenue.png").exists()
