# چک‌لیست تحویل — Online Retail II

| الزام | محل | معیار پذیرش |
|---|---|---|
| دیتاست معتبر | UCI 502 و `retail/scripts/prepare_data.py` | دریافت workbook رسمی با دو شیت؛ کنترل schema و شمار ردیف‌ها |
| شناخت و آماده‌سازی داده | `retail/src/data.py` | سیاست مستند برای missing، duplicate، cancellation، returns و قیمت/تعداد نامعتبر |
| EDA | `retail/src/eda.py` | روند ماهانه، کشور، محصول، مشتری، RFM و نمودارهای واقعی |
| بخش‌بندی مشتری | `retail/src/modeling.py` | RFM + K-Means، انتخاب k با silhouette و پروفایل خوشه |
| طبقه‌بندی | `temporal_prediction` | پیش‌بینی خرید مجدد در افق آینده، معیارهای F1/Precision/Recall/ROC-AUC و baseline |
| رگرسیون | `temporal_prediction` | ارزش پولی آینده با MAE/RMSE/R² و baseline |
| تحلیل سبد خرید | `basket_analysis` | FP-Growth، Support، Confidence، Lift |
| پیشنهاد محصول | `product_recommendations` | محصولات مرتبط بر اساس فاکتورهای مشترک |
| **نمره اضافه متن** | `product_text_analysis` | **TF-IDF روی Description، SVD، خوشه‌بندی محصولات و پیشنهاد محتوایی با cosine similarity** |
| گزارش | `retail/outputs/report_fa.md` | اعداد تولیدشده از اجرای pipeline، محدودیت‌ها و ارجاع UCI |
| وب‌سایت | `site/` | داشبورد RTL، نمودارها، مدل‌ها، پیشنهادها و نمره اضافه |
| ارائه | `presentation/slides.html` | اسلاید فارسی با دامنه و نتایج Online Retail II |
| بازتولید | `.github/workflows/retail-tests.yml` | دریافت داده، pytest، اجرای کامل pipeline و artifact |
