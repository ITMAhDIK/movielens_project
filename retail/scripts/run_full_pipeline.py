from __future__ import annotations
from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from retail.src.data import load_retail_workbook, prepare_transaction_sales, prepare_sales_lines
from retail.src.eda import run_eda
from retail.src.modeling import run_modeling

DATA = ROOT / "data/raw/online_retail_ii/online_retail_II.xlsx"
OUT = ROOT / "retail/outputs"
SITE_DATA = ROOT / "site/data"
def main():
    data = load_retail_workbook(DATA)
    transaction_sales = prepare_transaction_sales(data)
    customer_sales = prepare_sales_lines(data)
    audit = {
        "raw_rows": int(len(data)),
        "date_min": data["InvoiceDate"].min().isoformat(),
        "date_max": data["InvoiceDate"].max().isoformat(),
        "customers": int(data["Customer ID"].nunique()),
        "products": int(data["StockCode"].nunique()),
        "invoices": int(data["Invoice"].nunique()),
        "countries": int(data["Country"].nunique()),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_customer_rows": int(data["Customer ID"].isna().sum()),
        "cancelled_rows": int(data["Invoice"].astype("string").str.upper().str.startswith("C", na=False).sum()),
        "positive_sales_lines": int(len(transaction_sales)),
        "customer_modeling_lines": int(len(customer_sales)),
        "gross_positive_revenue_gbp": float(transaction_sales["Revenue"].sum()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pipeline_summary.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    run_eda(data, OUT / "eda")
    modeling = run_modeling(customer_sales, OUT / "modeling.json")
    monthly = pd.read_csv(OUT / "eda/tables/monthly_sales.csv").to_dict(orient="records")
    countries = pd.read_csv(OUT / "eda/tables/country_performance.csv").head(12).to_dict(orient="records")
    products = pd.read_csv(OUT / "eda/tables/top_products_by_revenue.csv").head(20).to_dict(orient="records")
    dashboard = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "source": "UCI Online Retail II",
        "audit": audit,
        "monthly_sales": monthly,
        "top_countries": countries,
        "top_products": products,
        "modeling": modeling,
    }
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    (SITE_DATA / "dashboard.json").write_text(json.dumps(dashboard, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Full pipeline complete.")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
