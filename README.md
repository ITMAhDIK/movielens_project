# پروژه سوم داده‌کاوی — Online Retail II

این شاخه نسخه‌ی پروژه را به **Online Retail II** منتقل می‌کند. پیاده‌سازی جدید در پوشه retail قرار دارد.

## دیتاست
- منبع رسمی: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- DOI: https://doi.org/10.24432/C5CG6D
- ارجاع: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
- مجوز اعلام‌شده توسط UCI: CC BY 4.0؛ ارجاع علمی و انتساب منبع را حفظ کنید.

فایل خام از طریق اسکریپت دریافت می‌شود و به‌صورت پیش‌فرض خارج از Git نگهداری می‌شود. در شاخه فعلی یک نسخه از فایل داده برای بازتولید آزمایش توسط مالک مخزن commit شده است.

## راه‌اندازی (Windows PowerShell)

توصیه می‌شود از Python 3.13 نسخه 64 بیتی استفاده کنید.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r retail/requirements.txt
python retail/scripts/prepare_data.py
python retail/scripts/run_audit.py
python retail/scripts/run_eda.py
python -m pytest retail/tests -q
```

خروجی‌های ممیزی و EDA در retail/outputs/ ساخته می‌شوند و به‌طور پیش‌فرض در Git نادیده گرفته می‌شوند.

## دامنه پروژه
1. ممیزی کیفیت و تحلیل اکتشافی (EDA)
2. تحلیل فروش، مرجوعی و رفتار زمانی
3. ساخت ویژگی‌های مشتری و RFM
4. خوشه‌بندی مشتریان
5. طبقه‌بندی ریسک عدم بازگشت با اعتبارسنجی زمانی
6. پیش‌بینی ارزش پولی آینده
7. تحلیل سبد خرید و قوانین انجمنی
8. پیشنهاد محصول و ارزیابی رتبه‌بندی
9. تحلیل خطا، بررسی استحکام و گزارش نهایی فارسی

## فازهای تکمیل‌شده و در حال اجرا
- Phase 0: دریافت، schema و ممیزی اولیه داده.
- Phase 1: پیاده‌سازی EDA بازتولیدپذیر، سیاست پاک‌سازی، جدول‌های خلاصه، نمودارها و ویژگی‌های RFM. اجرای کامل روی فایل اصلی و CI باید پیش از اعلام نهایی فاز تأیید شود.

جزئیات روش‌شناسی: retail/PHASE1_METHODS.md  
نقشه راه: retail/PROJECT_PLAN.md
