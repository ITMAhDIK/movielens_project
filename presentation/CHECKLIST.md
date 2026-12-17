# چک‌لیست روز ارائه

## قبل از رفتن

- [ ] لپتاپ شارژ کامل + شارژر همراه
- [ ] اسلایدها را یک بار کامل با کلید جهت‌دار مرور کن (چپ = بعدی، راست = قبلی)
- [ ] یادداشت ارائه‌دهنده (SPEAKER_NOTES.md) را روی گوشی یا چاپی همراه داشته باش
- [ ] زمان ارائه را با ساعت بگیر؛ هدف ۱۰ تا ۱۵ دقیقه

## ترتیب باز کردن (در مرورگر، از قبل در تب‌های جدا)

1. اسلایدها: https://itmahdik.github.io/movielens_project/presentation/slides.html
2. دمو: https://itmahdik.github.io/movielens_project/presentation/demo.html
3. گزارش نهایی: https://itmahdik.github.io/movielens_project/outputs/report_fa.html
4. ریپو: https://github.com/ITMAhDIK/movielens_project

## برنامه پشتیبان اگر اینترنت نبود

همه‌چیز روی خود لپتاپ هم کار می‌کند، بدون اینترنت:

- اسلایدها: فایل `presentation\slides.html` در پوشه پروژه (تصاویر داخل خود فایل‌اند)
- دمو: فایل `presentation\demo.html` (داده داخل خود فایل است)
- گزارش: `outputs\report_fa.pdf` یا `outputs\report_fa.html`
- دفترچه: `outputs\project.ipynb`

## دموی زنده با ترمینال (همه دستورها یکجا)

در PowerShell، داخل پوشه پروژه:

```powershell
cd "C:\Users\All Digital\OneDrive\Documents\Default Project\movielens_project"
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python recommend.py --user-id 42 --protocol warm --k 5
.\.venv\Scripts\python recommend.py --user-id 294 --protocol global --k 5
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python verify_outputs.py
```

نکته: ساخت محیط و نصب وابستگی‌ها را قبل از ارائه انجام بده تا وسط ارائه منتظر دانلود نمانی. اجرای کامل `run_project.py` چند دقیقه طول می‌کشد؛ وسط ارائه اجراش نکن، فقط اگر استاد خواست.

## سه عددی که باید حفظ باشی

- طبقه‌بندی: F1-macro برابر 0.7974، baseline تاریخی 0.8114 و بازه اختلاف شامل صفر
- رگرسیون: RMSE برابر 1.0419، میانگین تاریخی 1.0410
- پیشنهاددهنده warm: ALS با RMSE 1.0223، ولی Recall@5 با MostPopular برابر 0.0441

## سه محدودیتی که خودت اول بگو

1. متن فقط عنوان فیلم است، نه خلاصه داستان
2. در پروتکل global حدود ۹۰٪ آزمون شروع سرد است؛ برای همین warm جدا هست
3. آزمون در نسخه اول دیده شده؛ نتایج اکتشافی‌اند، نه آزمون دست‌نخورده
