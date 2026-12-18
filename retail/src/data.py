from __future__ import annotations
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
COLUMN_ALIASES = {"InvoiceNo": "Invoice", "UnitPrice": "Price", "CustomerID": "Customer ID"}

def load_retail_workbook(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run retail/scripts/prepare_data.py first.")
    frames = []
    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        for sheet in workbook.sheet_names:
            frame = pd.read_excel(workbook, sheet_name=sheet)
            frame["SourceSheet"] = sheet
            frames.append(frame)
    if not frames:
        raise ValueError("Workbook contains no worksheets.")
    data = pd.concat(frames, ignore_index=True)
    data = data.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in data.columns and v not in data.columns})
    missing = set(EXPECTED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset schema mismatch; missing columns: {sorted(missing)}")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    for col in ("Quantity", "Price", "Customer ID"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data

def build_quality_audit(data: pd.DataFrame) -> dict:
    invoice = data["Invoice"].astype("string").str.strip()
    cancelled = invoice.str.upper().str.startswith("C", na=False)
    return {
        "rows": int(len(data)), "columns": [str(c) for c in data.columns],
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": {str(c): int(n) for c, n in data.isna().sum().items()},
        "cancelled_invoice_rows": int(cancelled.sum()),
        "negative_quantity_rows": int(data["Quantity"].lt(0).sum()),
        "zero_or_negative_price_rows": int(data["Price"].le(0).sum()),
        "missing_customer_id_rows": int(data["Customer ID"].isna().sum()),
        "invalid_invoice_date_rows": int(data["InvoiceDate"].isna().sum()),
        "date_min": data["InvoiceDate"].min().isoformat() if data["InvoiceDate"].notna().any() else None,
        "date_max": data["InvoiceDate"].max().isoformat() if data["InvoiceDate"].notna().any() else None,
        "unique_customers_nonmissing": int(data["Customer ID"].nunique()),
        "unique_products": int(data["StockCode"].nunique()),
        "unique_invoices": int(data["Invoice"].nunique()),
        "countries": int(data["Country"].nunique()),
    }

def _positive_sales_mask(data: pd.DataFrame) -> pd.Series:
    invoice = data["Invoice"].astype("string").str.strip()
    return data["InvoiceDate"].notna() & data["Quantity"].gt(0) & data["Price"].gt(0) & ~invoice.str.upper().str.startswith("C", na=False)

def prepare_transaction_sales(data: pd.DataFrame) -> pd.DataFrame:
    """Positive sales view retaining rows with unknown customer identity."""
    sales = data.loc[_positive_sales_mask(data)].copy()
    sales["Revenue"] = sales["Quantity"] * sales["Price"]
    sales["Invoice"] = sales["Invoice"].astype("string")
    sales["StockCode"] = sales["StockCode"].astype("string")
    sales["Customer ID"] = sales["Customer ID"].astype("Int64").astype("string")
    return sales

def prepare_sales_lines(data: pd.DataFrame) -> pd.DataFrame:
    """Customer-modeling view; requires an identified customer."""
    sales = prepare_transaction_sales(data)
    sales = sales.loc[sales["Customer ID"].notna()].copy()
    sales["Customer ID"] = sales["Customer ID"].astype("int64").astype("string")
    return sales
