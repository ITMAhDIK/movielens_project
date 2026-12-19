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
    _write_persian_report(audit, modeling, OUT / "report_fa.md")
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    (SITE_DATA / "dashboard.json").write_text(json.dumps(dashboard, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Full pipeline complete.")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()


def _write_persian_report(audit: dict, modeling: dict, path: Path) -> None:
    seg = modeling.get("segmentation", {})
    pred = modeling.get("prediction", {})
    cls = pred.get("classification", {})
    reg = pred.get("regression", {})
    basket = modeling.get("basket", {})
    txt = modeling.get("text_analysis", {})
    lines = [
        "# گزارش پروژه داده‌کاوی — Online Retail II", "",
        "## ۱. معرفی داده",
        "این مطالعه فقط از مجموعه‌داده رسمی Online Retail II مخزن UCI استفاده می‌کند. فایل شامل دو کاربرگ سالانه و تراکنش‌های یک خرده‌فروشی آنلاین بریتانیایی است.",
        f"- تعداد ردیف خام: {audit['raw_rows']:,}",
        f"- بازه زمانی: {audit['date_min']} تا {audit['date_max']}",
        f"- فاکتورهای یکتا: {audit['invoices']:,}",
        f"- مشتریان دارای شناسه: {audit['customers']:,}",
        f"- محصولات یکتا: {audit['products']:,}",
        f"- کشورهای ثبت‌شده: {audit['countries']:,}", "",
        "## ۲. کیفیت داده و آماده‌سازی",
        f"- مقادیر تکراری دقیق: {audit['duplicate_rows']:,}",
        f"- ردیف‌های بدون شناسه مشتری: {audit['missing_customer_rows']:,}",
        f"- ردیف‌های فاکتور لغوشده: {audit['cancelled_rows']:,}",
        f"- ردیف‌های فروش با تعداد مثبت و قیمت مثبت: {audit['positive_sales_lines']:,}",
        f"- ردیف‌های قابل استفاده در تحلیل مشتری: {audit['customer_modeling_lines']:,}",
        f"- درآمد ناخالص ردیف‌های فروش مثبت: £{audit['gross_positive_revenue_gbp']:,.2f}",
        "ردیف‌های خام حذف یا بازنویسی نمی‌شوند. لغو سفارش‌ها و مرجوعی‌ها در ممیزی حفظ می‌شوند؛ فروش مثبت برای تحلیل درآمد از فاکتورهای لغوشده، تعداد غیرمثبت، قیمت غیرمثبت و تاریخ نامعتبر جدا می‌شود. درآمد گزارش‌شده خالص حسابداری نیست؛ مرجوعی‌ها به فاکتور اصلی تطبیق داده نشده‌اند.", "",
        "## ۳. تحلیل اکتشافی",
        "خروجی‌های روند ماهانه، عملکرد کشورها، محصولات برتر، خلاصه مشتریان و RFM در پوشه eda/tables و نمودارها در eda/figures تولید شده‌اند.",
        "RFM شامل تازگی آخرین خرید، تعداد فاکتورهای متمایز و ارزش پولی خریدهای مثبت است. شناسه مشتری مفقود برای مدل‌های مشتری حدس زده یا جایگزین نمی‌شود.", "",
        "## ۴. خوشه‌بندی مشتریان",
        f"- وضعیت: {seg.get('status', 'نامشخص')}",
        f"- تعداد مشتریان: {seg.get('customers', 0):,}",
        f"- تعداد خوشه منتخب: {seg.get('selected_k', '—')}",
        f"- امتیاز سیلوئت: {seg.get('silhouette', '—')}", "",
        "## ۵. پیش‌بینی زمانی خرید مجدد و ارزش آینده",
        f"- وضعیت طبقه‌بندی: {cls.get('status', 'نامشخص')}",
        f"- نقطه برش آزمون: {cls.get('test_cutoff', '—')}",
        f"- افق برچسب: {cls.get('label_horizon_days', '—')} روز",
        f"- F1: {cls.get('f1', '—')}",
        f"- ROC-AUC: {cls.get('roc_auc', '—')}",
        f"- وضعیت رگرسیون: {reg.get('status', 'نامشخص')}",
        f"- MAE: {reg.get('mae_gbp', '—')} پوند",
        f"- RMSE: {reg.get('rmse_gbp', '—')} پوند",
        "ویژگی‌ها فقط از تراکنش‌های قبل از نقطه برش ساخته می‌شوند و هدف از بازه آینده محاسبه می‌شود. اعداد مدل فقط در صورت وضعیت ok قابل تفسیرند.", "",
        "## ۶. تحلیل سبد خرید و پیشنهاد محصول",
        f"- وضعیت تحلیل سبد: {basket.get('status', 'نامشخص')}",
        f"- تعداد سبدهای چندمحصولی: {basket.get('baskets', 0):,}",
        f"- تعداد قواعد: {len(basket.get('rules', [])):,}",
        "هم‌رخدادی محصولات در یک فاکتور به معنی رابطه علّی نیست. پیشنهادهای مبتنی بر خرید مشترک نیز یک خط مبنای توصیفی هستند.", "",
        "## ۷. نمره اضافه: متن شرح محصولات",
        f"- وضعیت: {txt.get('status', 'نامشخص')}",
        f"- محصولات تحلیل‌شده: {txt.get('products_analyzed', 0):,}",
        f"- اندازه واژگان TF-IDF: {txt.get('vocabulary_size', '—')}",
        f"- مؤلفه‌های SVD: {txt.get('svd_components', '—')}",
        f"- واریانس توضیح‌داده‌شده SVD: {txt.get('explained_variance_ratio', '—')}",
        "در این بخش، ستون Description همین دیتاست با TF-IDF و n-gramهای تک‌واژه‌ای و دوتایی بردارسازی می‌شود؛ سپس TruncatedSVD برای نمایش کم‌بعد و خوشه‌بندی محصولات استفاده می‌شود. شباهت کسینوسی متن برای یافتن محصولات با شرح مشابه به کار می‌رود. این روش از عنوان یا متن MovieLens استفاده نمی‌کند و هیچ داده بیرونی به شرح محصولات اضافه نمی‌کند.",
        "شباهت متنی به‌تنهایی اثبات‌کننده خرید مشترک یا ترجیح واقعی نیست؛ بنابراین پیشنهادهای متنی به‌عنوان تحلیل محتوایی و نمره اضافه گزارش می‌شوند، نه پیش‌بینی تأییدشده رفتار آینده.", "",
        "## ۸. محدودیت‌ها",
        "شناسه مشتری در بخشی از داده خام مفقود است. درآمد، ناخالص فروش مثبت است و مرجوعی‌ها به خرید اولیه متصل نشده‌اند. مدل‌های پیش‌بینی به تعریف نقطه برش و افق ۹۰روزه وابسته‌اند. نتایج توصیفی و پیش‌بینی آفلاین، رابطه علّی یا تضمین عملکرد در کسب‌وکارهای دیگر را نشان نمی‌دهند.", "",
        "## منبع و ارجاع",
        "Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D",
        "مجوز اعلام‌شده در UCI: Creative Commons Attribution 4.0 (CC BY 4.0).",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
