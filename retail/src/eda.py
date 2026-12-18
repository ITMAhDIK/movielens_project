from __future__ import annotations
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from retail.src.data import build_quality_audit, prepare_sales_lines, prepare_transaction_sales
from retail.src.features import build_customer_rfm

def run_eda(data: pd.DataFrame, output_dir: str | Path) -> dict:
    """Create reproducible EDA tables, charts, and customer features."""
    out = Path(output_dir)
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    audit = build_quality_audit(data)
    tx = prepare_transaction_sales(data)
    customer_sales = prepare_sales_lines(data)
    monthly = (tx.assign(Month=tx["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("Month", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Invoices=("Invoice", "nunique"), Units=("Quantity", "sum"), Lines=("Invoice", "size")))
    monthly.to_csv(tables / "monthly_sales.csv", index=False)
    country = (tx.groupby("Country", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Invoices=("Invoice", "nunique"), Customers=("Customer ID", "nunique"), Units=("Quantity", "sum"))
        .sort_values("Revenue", ascending=False))
    country.to_csv(tables / "country_performance.csv", index=False)
    products = (tx.groupby(["StockCode", "Description"], dropna=False, as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"), Invoices=("Invoice", "nunique"))
        .sort_values(["Revenue", "Units"], ascending=False).head(30))
    products.to_csv(tables / "top_products_by_revenue.csv", index=False)
    customers = (customer_sales.groupby("Customer ID", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Invoices=("Invoice", "nunique"), Units=("Quantity", "sum"),
             FirstPurchase=("InvoiceDate", "min"), LastPurchase=("InvoiceDate", "max"))
        .sort_values("Revenue", ascending=False))
    customers.to_csv(tables / "customer_summary.csv", index=False)
    cutoff = tx["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = build_customer_rfm(customer_sales, as_of=cutoff)
    rfm.to_csv(tables / "customer_rfm.csv", index=False)

    monthly["MonthDate"] = pd.to_datetime(monthly["Month"])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly["MonthDate"], monthly["Revenue"], marker="o", linewidth=1.5)
    ax.set(title="Monthly gross sales revenue (positive sales lines)", xlabel="Month", ylabel="Revenue (GBP)")
    ax.grid(True, alpha=0.25); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(figures / "monthly_revenue.png", dpi=160); plt.close(fig)
    for frame, label, title, filename in [
        (country.head(12).sort_values("Revenue"), "Country", "Top countries by revenue", "top_countries.png"),
        (products.head(15).sort_values("Revenue"), "StockCode", "Top products by revenue", "top_products.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(frame[label].astype(str), frame["Revenue"])
        ax.set(title=title, xlabel="Revenue (GBP)", ylabel=label)
        fig.tight_layout(); fig.savefig(figures / filename, dpi=160); plt.close(fig)
    for column, title, xlabel, filename in [
        ("Monetary", "Customer monetary value distribution", "Customer revenue (GBP)", "customer_monetary_distribution.png"),
        ("RecencyDays", "Customer recency distribution", "Days since last purchase", "customer_recency_distribution.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(rfm[column], bins=50)
        ax.set(title=title, xlabel=xlabel, ylabel="Number of customers")
        fig.tight_layout(); fig.savefig(figures / filename, dpi=160); plt.close(fig)

    summary = {
        "audit": audit,
        "positive_sales_lines_including_unknown_customer": int(len(tx)),
        "customer_modeling_sales_lines": int(len(customer_sales)),
        "sales_revenue_gbp": float(tx["Revenue"].sum()),
        "sales_invoices": int(tx["Invoice"].nunique()),
        "sales_customers_identified": int(customer_sales["Customer ID"].nunique()),
        "sales_products": int(tx["StockCode"].nunique()),
        "sales_countries": int(tx["Country"].nunique()),
        "customer_rfm_cutoff": cutoff.isoformat(),
        "customer_rfm_rows": int(len(rfm)),
        "interpretation_note": "Gross positive-line revenue before returns are matched to original purchases; not net accounting revenue.",
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(summary, monthly, country, rfm, out / "EDA_REPORT.md")
    return summary

def _write_report(summary: dict, monthly: pd.DataFrame, country: pd.DataFrame, rfm: pd.DataFrame, path: Path) -> None:
    audit = summary["audit"]
    top_country = country.iloc[0] if not country.empty else None
    top_month = monthly.loc[monthly["Revenue"].idxmax()] if not monthly.empty else None
    lines = [
        "# Online Retail II — Exploratory Data Analysis", "", "## Dataset coverage",
        f"- Raw rows: {audit['rows']:,}", f"- Date range: {audit['date_min']} to {audit['date_max']}",
        f"- Unique invoices: {audit['unique_invoices']:,}", f"- Identified customers: {audit['unique_customers_nonmissing']:,}",
        f"- Unique products: {audit['unique_products']:,}", f"- Countries: {audit['countries']:,}", "",
        "## Data quality", f"- Exact duplicate rows: {audit['duplicate_rows']:,}",
        f"- Missing customer IDs: {audit['missing_customer_id_rows']:,}",
        f"- Cancelled invoice rows: {audit['cancelled_invoice_rows']:,}",
        f"- Negative quantity rows: {audit['negative_quantity_rows']:,}",
        f"- Non-positive price rows: {audit['zero_or_negative_price_rows']:,}",
        f"- Invalid invoice dates: {audit['invalid_invoice_date_rows']:,}", "",
        "No rows are silently deduplicated. Cancellation and return records remain in the raw audit layer. Positive-sales views exclude cancellation invoices, non-positive quantity/price, and invalid dates. Customer-level modeling additionally requires a known customer ID.", "",
        "## Positive-sales overview",
        f"- Positive sales lines including unknown customer: {summary['positive_sales_lines_including_unknown_customer']:,}",
        f"- Customer-modeling sales lines: {summary['customer_modeling_sales_lines']:,}",
        f"- Gross positive-line revenue: GBP {summary['sales_revenue_gbp']:,.2f}",
        f"- Positive-sales invoices: {summary['sales_invoices']:,}",
        f"- Identified customers in modeling view: {summary['sales_customers_identified']:,}", "",
        "## Patterns",
    ]
    if top_country is not None:
        lines.append(f"- Highest-revenue country: {top_country['Country']} (GBP {top_country['Revenue']:,.2f}).")
    if top_month is not None:
        lines.append(f"- Highest-revenue month: {top_month['Month']} (GBP {top_month['Revenue']:,.2f}).")
    lines += ["", "## Customer features", f"- RFM customers: {len(rfm):,}",
        f"- RFM cutoff: {summary['customer_rfm_cutoff']}",
        "- Recency is measured from the last observed purchase to the cutoff.",
        "- Frequency counts distinct invoices; Monetary is gross positive-line revenue.", "",
        "## Generated outputs",
        "- tables/monthly_sales.csv; tables/country_performance.csv; tables/top_products_by_revenue.csv",
        "- tables/customer_summary.csv; tables/customer_rfm.csv",
        "- figures/monthly_revenue.png; figures/top_countries.png; figures/top_products.png",
        "- figures/customer_monetary_distribution.png; figures/customer_recency_distribution.png", "",
        "## Limitations",
        "Revenue is Quantity × Price and is gross positive-line revenue. Returns have not yet been matched to original purchases, so this is not net recognized revenue. Customer IDs are missing for a material share of raw rows, limiting customer-level coverage. These are descriptive associations, not causal findings.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
