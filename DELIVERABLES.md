# تطبیق تحویل با صورت پروژه

| الزام | محل پیاده‌سازی | خروجی و تحلیل |
| --- | --- | --- |
| شناخت و آماده‌سازی داده | `src/data.py` | بخش ۱ گزارش، `outputs/artifacts/data_audit.json` و `splits.csv` |
| خوشه‌بندی کاربر | `make_features` و `cluster_search` | `clustering.csv`، `user_cluster_profiles.csv`، مقایسه ویژگی خوشه در مدل‌های نظارت‌شده |
| خوشه‌بندی فیلم (مسیر اضافه) | `make_features` | `item_cluster_profiles.csv`، مقایسه پیشنهاد درون خوشه با کاندیدهای آزاد |
| حداقل دو طبقه‌بند | Logistic Regression و Random Forest در `src/supervised.py` | `classification.csv` شامل Accuracy/Precision/Recall/F1 و F1-macro؛ `confusion_matrix.csv` و تصویر آن |
| اثر حذف/افزودن خوشه | `with_audience` در برابر `with_clusters` | بخش‌های ۳ و ۴ گزارش و جداول مقایسه |
| حداقل دو رگرسور | Ridge و HistGradientBoosting | `regression.csv` شامل RMSE و MAE |
| ویژگی فیلم در برابر فیلم+کاربر+خوشه | پنج سطح ویژگی در `run_regression` | بخش ۴ و `regression_ablation.png` |
| سیستم پیشنهاددهنده | ItemCF و ALS در `src/recommenders.py` | `recommenders.csv` شامل RMSE/MAE و Precision@5/Recall@5 |
| پنج پیشنهاد | `run_recommenders` و `recommend.py` | `outputs/recommendations.csv`، `outputs/warm/recommendations.csv` و بخش ۸ گزارش |
| جدول جامع همه مدل‌ها | `src/reporting.py` | `outputs/metrics/all_models.csv` و بخش ۹ گزارش |
| تحلیل خطا در ژانر/خوشه/کاربر | `error_analysis` | `error_analysis.csv` و بخش ۸ گزارش |
| نتیجه‌گیری و بهبود | گزارش تولیدشده از نتایج واقعی | بخش ۱۰ گزارش |
| نمره اضافه متن | عنوان فیلم → TF-IDF → SVD | بخش ۶؛ خوشه‌بندی متنی و مقایسه با/بدون متن در هر دو مسئله نظارت‌شده |
| بازتولید و صحت ارزیابی | بذر ۴۲، `tests/test_evaluation.py`، `verify_outputs.py` | `requirements-lock.txt`، `run_environment.json`، `verification.json` |
| تحلیل عدم‌قطعیت (افزوده نسخه دوم) | `src/statistics.py` | بخش ۷ گزارش؛ bootstrap زوجی ۱۰۰۰ بار |
| ارزیابی کاربران دارای سابقه (افزوده نسخه دوم) | `per_user_temporal_split` | بخش ۵، فایل‌های `outputs/warm/` و جداول مستقل |
| دفترچه اجرای کامل | `execute_notebook.py` | `outputs/project.ipynb` با خروجی واقعی همه سلول‌ها |

گزارش نهایی فارسی در `outputs/report_fa.pdf` و `outputs/report_fa.html` است. داده اصلی از GroupLens دانلود می‌شود؛ متن استفاده‌شده عنوان فیلم است، نه خلاصه داستان. محدودیت شروع سرد ناشی از تفکیک زمانی و عدم تضمین بهبود با متن/خوشه در گزارش توضیح داده شده‌اند.
