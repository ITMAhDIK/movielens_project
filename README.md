# آزمایشگاه هوشمندی خرده‌فروشی — پروژه داده‌کاوی Online Retail II

پروژه دانشگاهی داده‌کاوی با تحلیل اکتشافی، بخش‌بندی مشتریان، پیش‌بینی خرید مجدد و ارزش آینده، تحلیل سبد خرید، پیشنهاد محصولات و نمره اضافه مبتنی بر متن شرح محصولات.

> **قانون منبع داده:** تمام پروژه، از EDA تا نمره اضافه، فقط از دیتاست رسمی **UCI Online Retail II** استفاده می‌کند. هیچ داده MovieLens، دیتاست جایگزین یا متن بیرونی وارد تحلیل نشده است.

## سایت و مخزن
- داشبورد: https://itmahdik.github.io/movielens_project/
- مخزن: https://github.com/ITMAhDIK/movielens_project
- شاخه توسعه: `feat/online-retail-ii`

## منبع داده
- [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- DOI: [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)
- سازنده: Daqing Chen
- مجوز اعلام‌شده: CC BY 4.0
- 1,067,371 ردیف تراکنش، هشت ویژگی و بازه 1 دسامبر 2009 تا 9 دسامبر 2011.
- فایل اصلی: `online_retail_II.xlsx` با دو کاربرگ سالانه. در CI مستقیماً از UCI دریافت می‌شود.

## محتوای علمی
| بخش | روش | خروجی |
|---|---|---|
| ممیزی و EDA | Pandas، آمار توصیفی و نمودار | داده مفقود، تکراری، لغو/مرجوعی، ماه، کشور، محصول و مشتری |
| بخش‌بندی مشتری | RFM + K-Means | پروفایل خوشه‌ها و امتیاز سیلوئت |
| پیش‌بینی خرید مجدد | Random Forest با cutoff زمانی | F1، Precision، Recall، ROC AUC و baseline |
| پیش‌بینی ارزش آینده | Random Forest Regression | MAE، RMSE، R² و baseline |
| تحلیل سبد خرید | FP-Growth و association rules | Support، Confidence و Lift |
| پیشنهاد محصول | هم‌خریدی در سطح فاکتور | محصولات مرتبط بر اساس خرید مشترک |
| **نمره اضافه متن** | **TF-IDF روی Description، TruncatedSVD، خوشه‌بندی و cosine similarity** | **خوشه محصولات و پیشنهاد محتوایی مشابه** |

## سیاست‌های مهم
- داده خام بدون تغییر حفظ می‌شود.
- فاکتورهای لغوشده و تعدادهای منفی از ممیزی حذف نمی‌شوند.
- فروش مثبت برای تحلیل درآمد شامل تاریخ معتبر، تعداد مثبت، قیمت مثبت و فاکتور غیرلغوشده است.
- شناسه مشتری مفقود در تحلیل تراکنش و محصول می‌ماند اما وارد مدل مشتری نمی‌شود.
- درآمد Quantity × Price بر حسب GBP و ناخالص فروش مثبت است؛ مرجوعی‌ها به خرید اولیه تطبیق داده نشده‌اند.
- هم‌خریدی و شباهت متن رابطه علّی را اثبات نمی‌کنند.
- ارزیابی آینده‌نگر باید بر اساس زمان باشد، نه split تصادفی.

## ساخت محلی در Windows
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r retail/requirements.txt
python retail/scripts/prepare_data.py
python -m pytest retail/tests -q
python retail/scripts/run_full_pipeline.py
python -m http.server 8000 --directory site
```
سپس `http://localhost:8000` را باز کنید.

## ساختار
```text
retail/
  scripts/       دریافت داده، ممیزی، EDA و اجرای کامل
  src/           پاک‌سازی، ویژگی‌ها، EDA و مدل‌ها
  tests/         آزمون‌های واحد
  outputs/       خروجی‌های تولیدشده و گزارش فارسی
site/
  index.html     داشبورد فارسی RTL
  assets/        CSS، JavaScript و favicon
  data/          JSON داشبورد تولیدشده توسط CI
presentation/    اسلاید و یادداشت ارائه
.github/workflows/retail-tests.yml
```

## CI و انتشار
Push روی شاخه توسعه، دانلود دیتاست رسمی، آزمون‌ها و اجرای کامل pipeline را انجام می‌دهد و خروجی‌ها را به‌صورت artifact ذخیره می‌کند. انتشار GitHub Pages از شاخه اصلی انجام می‌شود و تنها پس از عبور از اعتبارسنجی باید نسخه نهایی به آن منتقل شود.

## ارجاع
Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
