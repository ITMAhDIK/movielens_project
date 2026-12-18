from __future__ import annotations
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from retail.src.data import load_retail_workbook  # noqa: E402
from retail.src.eda import run_eda  # noqa: E402
DATA_PATH = ROOT / "data/raw/online_retail_ii/online_retail_II.xlsx"
OUTPUT_DIR = ROOT / "retail/outputs/eda"
def main() -> None:
    data = load_retail_workbook(DATA_PATH)
    summary = run_eda(data, OUTPUT_DIR)
    print(f"EDA completed. Customers: {summary['sales_customers_identified']:,}")
    print(f"Gross positive-line revenue: GBP {summary['sales_revenue_gbp']:,.2f}")
    print(f"Report: {OUTPUT_DIR / 'EDA_REPORT.md'}")
if __name__ == "__main__":
    main()
