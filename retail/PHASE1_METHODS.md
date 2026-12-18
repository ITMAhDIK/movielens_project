# Phase 1 — EDA, Cleaning, and Customer Feature Store

## Reproducible commands

```powershell
python retail/scripts/run_audit.py
python retail/scripts/run_eda.py
python -m pytest retail/tests -q
```

Generated artifacts are written beneath retail/outputs/ and excluded from Git by default.

## Data views and cleaning contract

1. Raw layer: all source rows remain unchanged.
2. Positive transaction sales: valid timestamps, positive quantity and unit price, and invoice IDs not beginning with C. Missing customer IDs remain for transaction, country, and product summaries.
3. Customer modeling sales: positive transaction sales additionally require a known customer ID.

No exact duplicate is automatically removed. The audit reports duplicates because repeated invoice lines may be legitimate or data-entry duplicates; deduplication requires a documented rule and sensitivity analysis.

Revenue is Quantity multiplied by Price in GBP. It is gross positive-line revenue, not net revenue after matching returns to original purchases.

## Outputs

- eda/EDA_REPORT.md and eda/eda_summary.json
- eda/tables/monthly_sales.csv
- eda/tables/country_performance.csv
- eda/tables/top_products_by_revenue.csv
- eda/tables/customer_summary.csv
- eda/tables/customer_rfm.csv
- eda/figures/*.png

## Interpretation safeguards

- Missing customer identity is not imputed.
- Cancellation and return rows remain in raw data and audit.
- RFM cutoff is the day after the last observed timestamp.
- RFM is descriptive and uses the full observation period; it is not a predictive evaluation dataset.
- Product and customer identifiers are categorical keys, not numeric measurements.
- Rankings are descriptive, not causal.
