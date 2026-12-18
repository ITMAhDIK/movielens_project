from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from retail.src.data import build_quality_audit, load_retail_workbook  # noqa: E402

DATA_PATH = ROOT / "data/raw/online_retail_ii/online_retail_II.xlsx"
OUTPUT_DIR = ROOT / "retail/outputs"


def main() -> None:
    data = load_retail_workbook(DATA_PATH)
    audit = build_quality_audit(data)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / "data_audit.json"
    output.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"\nAudit saved to: {output}")


if __name__ == "__main__":
    main()
