import pandas as pd

from retail.src.data import build_quality_audit, prepare_sales_lines


def sample_data():
    return pd.DataFrame({
        "Invoice": ["10001", "C10002", "10003", "10004"],
        "StockCode": ["A", "B", "C", "D"],
        "Description": ["a", "b", "c", "d"],
        "Quantity": [2, -1, 3, 1],
        "InvoiceDate": pd.to_datetime([
            "2010-01-01", "2010-01-02", "2010-01-03", None
        ]),
        "Price": [5.0, 4.0, 0.0, 2.0],
        "Customer ID": [1.0, 1.0, None, 2.0],
        "Country": ["UK", "UK", "France", "UK"],
        "SourceSheet": ["Year 2009-2010"] * 4,
    })


def test_audit_counts_cancellations_and_missing_customers():
    audit = build_quality_audit(sample_data())
    assert audit["rows"] == 4
    assert audit["cancelled_invoice_rows"] == 1
    assert audit["missing_customer_id_rows"] == 1
    assert audit["negative_quantity_rows"] == 1
    assert audit["zero_or_negative_price_rows"] == 1


def test_sales_view_excludes_returns_invalid_prices_and_missing_dates():
    sales = prepare_sales_lines(sample_data())
    assert len(sales) == 1
    assert sales.iloc[0]["Revenue"] == 10.0
    assert sales.iloc[0]["Customer ID"] == "1"
