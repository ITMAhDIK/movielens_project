# پروژه سوم درس داده‌کاوی — نسخه بازبینی‌شده

تحلیل، خوشه‌بندی، طبقه‌بندی، رگرسیون و پیشنهاد فیلم با **MovieLens 100K**

## خلاصه نتایج و دامنه ادعاها

تمام اعداد این گزارش از اجرای کد روی داده اصلی تولید شده‌اند؛ بذر تصادفی ۴۲ است. هر دو مسیر خوشه‌بندی کاربر و فیلم، حداقل دو الگوریتم برای هر مسئله نظارت‌شده، دو روش اشتراکی و آزمایش متن پیاده شده‌اند. جدول زیر مدل‌های منتخب اعتبارسنجی را نشان می‌دهد؛ بازه‌ها bootstrap صدک ۹۵٪ هستند.

| task | model | metric | test [95% CI] |
| --- | --- | --- | --- |
| Product classification | LogisticRegression/item_only | F1-macro | 0.7974 [0.7712, 0.8259] |
| Rating regression | HistGradientBoosting/with_text | RMSE | 1.0419 [1.0018, 1.0804] |
| Rating / global time | ItemMean | RMSE | 1.0351 [0.9951, 1.0770] |
| Ranking / global time | MostPopular | Recall@5 | 0.0382 [0.0284, 0.0508] |
| Rating / per-user time | ALS_rank16_reg10 | RMSE | 1.0223 [0.9986, 1.0430] |
| Ranking / per-user time | MostPopular | Recall@5 | 0.0441 [0.0371, 0.0524] |

نسخه اول از نظر پوشش خواسته‌ها کامل بود، اما ارزیابی جهانی آن عمدتاً کاربران جدید را می‌سنجید، مقیاس‌دهی متغیرهای نادر می‌توانست خوشه بسیار کوچک بسازد و دفترچه بیشتر نمایش‌دهنده نتایج بود. این نسخه، ارزیابی مستقل کاربران دارای سابقه، کنترل اندازه و پایداری خوشه، baselineهای قوی‌تر، مقایسه با تنظیمات ثابت، عدم‌قطعیت و دفترچه واقعاً قابل اجرا را اضافه می‌کند. **آزمون این داده در نسخه اول دیده شده است؛ بنابراین نتایج بازبینی‌شده اکتشافی‌اند و یک آزمون تازه و دست‌نخورده محسوب نمی‌شوند.** الگوریتم انتخاب مدل در هر اجرا فقط برچسب اعتبارسنجی را استفاده می‌کند؛ این موضوع محدودیت بازاستفاده از آزمون را از بین نمی‌برد.

## ۱. شناخت و آماده‌سازی داده

داده شامل 100,000 امتیاز ۱ تا ۵ از 943 کاربر به 1,682 فیلم است. چگالی ماتریس 6.30% و تنکی 93.70% است. تعداد جفت تکراری صفر است. شناسه‌ها، اتصال جداول، کامل‌بودن امتیازها و دامنه سن/ژانر با کنترل اجرایی بررسی شده‌اند. 1 تاریخ انتشار خالی وجود دارد؛ سال از عنوان و سپس میانه سال‌ها جای‌گذاری می‌شود. داده مصنوعی یا جایگزین ساخته نشده است.

| جدول | واحد مشاهده | ستون‌های مهم | کاربرد |
| --- | --- | --- | --- |
| u.data | کاربر–فیلم | user_id, item_id, rating, timestamp | هدف، تاریخچه و ماتریس امتیاز |
| u.item | فیلم | title, release_date, 19 genres | ویژگی ساختاری، متن و دسترس‌پذیری |
| u.user | کاربر | age, gender, occupation | ویژگی جمعیت‌شناختی |

کد پستی حذف شده است. شناسه مستقیم کاربر و فیلم در مدل‌های نظارت‌شده ویژگی نیست؛ در مدل اشتراکی برای آدرس‌دهی ماتریس به کار می‌رود. عنوان فیلم متن کوتاه مجموعه است؛ خلاصه داستان یا نقد در این داده وجود ندارد. دسته‌های جنسیت همان دسته‌های ثبت‌شده در داده قدیمی هستند و نماینده همه کاربران امروز نیستند.

![شناخت داده](figures/eda.png)

### دو پرسش و دو پروتکل جدا

| پروتکل | پرسش | تقسیم | محدودیت |
| --- | --- | --- | --- |
| global | پیش‌بینی در تاریخ تقویمی آینده، شامل کاربران جدید | ۵۰٪ تاریخچه، ۲۰٪ آموزش، ۱۵٪ اعتبارسنجی، ۱۵٪ آزمون | شروع سرد زیاد؛ تاریخچه ویژگی‌ها ثابت است |
| warm | تکمیل ترجیح کاربران دارای سابقه | حدود ۷۰/۱۵/۱۵ برای هر کاربر به ترتیب زمان خودش | ترتیب جهانی کاربران حفظ نمی‌شود؛ شبیه‌سازی استقرار در یک تاریخ واحد نیست |

تفکیک جهانی بر حسب UTC:

| split | ratings | users | items | start_UTC | end_UTC |
| --- | --- | --- | --- | --- | --- |
| history | 50002 | 491 | 1466 | 1997-09-20 03:05:10 | 1997-12-22 21:42:24 |
| train | 19999 | 292 | 1420 | 1997-12-22 21:43:02 | 1998-02-09 15:47:51 |
| validation | 14999 | 247 | 1382 | 1998-02-09 15:48:49 | 1998-03-27 22:06:54 |
| test | 15000 | 226 | 1394 | 1998-03-27 22:07:03 | 1998-04-22 23:10:38 |

مرزها هیچ timestamp مشترکی ندارند. ویژگی‌های وابسته به هدف و خوشه‌های مسئله‌های نظارت‌شده **فقط از تاریخچه ۵۰٪ اولیه** ساخته می‌شوند. حتی امتیاز ردیف آموزش وارد ویژگی همان ردیف نمی‌شود. عنوان و مشخصات ثابت کاتالوگ از پیش معلوم فرض می‌شوند؛ TF-IDF/SVD بدون برچسب روی این کاتالوگ برازش می‌شوند. این یک فرض کاتالوگ ثابت است و تعمیم به فیلم کاملاً خارج از کاتالوگ را اندازه نمی‌گیرد.

کاربران فاقد تاریخچه، میانگین کل، تعداد صفر و ترجیح ژانری پیش‌فرض می‌گیرند. میانگین فیلم با ۱۰ مشاهده مجازی و ترجیح ژانری کاربر با ۵ مشاهده مجازی هموار می‌شود. جای‌گذاری، استانداردسازی و one-hot مدل نظارت‌شده فقط روی آموزش برازش می‌شود. شناسه خوشه متغیر دسته‌ای است و ترتیب عددی ندارد.

در پروتکل warm، timestampهای مساوی هر کاربر جدا نمی‌شوند؛ نزدیک‌ترین مرز مجاز به نسبت‌های هدف انتخاب می‌شود و هر سه بخش غیرخالی‌اند. تعداد واقعی:

| split | ratings | users |
| --- | --- | --- |
| train | 69816 | 943 |
| validation | 15007 | 943 |
| test | 15177 | 943 |

تمام 943 کاربر در آموزش warm سابقه دارند. ویژگی‌ها و خوشه‌های warm دوباره **فقط از آموزش همان پروتکل** ساخته می‌شوند؛ برچسب‌ها یا خوشه‌های وابسته به امتیاز نسخه جهانی وارد آموزش آن نمی‌شوند. امتیازهای سایر کاربران ممکن است بعد از آزمون یک کاربر رخ داده باشند؛ به همین دلیل warm فقط آزمایش تکمیل ترجیح است. عددهای دو پروتکل مستقیماً قابل نسبت‌دادن به تغییر الگوریتم نیستند.

## ۲. خوشه‌بندی کاربران و فیلم‌ها

بردار کاربر شامل سن، جنسیت/شغل، میانگین، انحراف معیار، log(1+تعداد امتیاز) و میانگین امتیاز به ۱۹ ژانر است. بردار فیلم شامل ژانرها، سال، میانگین هموارشده و log(1+تعداد امتیاز) است. مسیر متنی مؤلفه‌های عنوان را اضافه می‌کند.

برای جلوگیری از بزرگ‌نمایی دسته‌های نادر، متغیرهای دودویی بر انحراف معیار کوچک تقسیم نمی‌شوند. مقادیر پیوسته استاندارد و به [−۳،۳] محدود می‌شوند. بلوک پیوسته، دودویی و متن هر یک به انرژی متوسط یک نرمال می‌شوند؛ تمام مقیاس‌ها از موجودیت‌های فعال در داده برازش محاسبه می‌شوند. KMeans با ۱۵ شروع و kهای ۳،۵،۸ اجرا می‌شود. خوشه‌ای با کمتر از max(5, ceil(0.02×تعداد موجودیت فعال)) عضو پذیرفته نمی‌شود؛ سپس بیشترین silhouette میان گزینه‌های مجاز انتخاب می‌شود.

| family | k | silhouette | min_cluster_size | acceptable_size | seed_stability_ari | selected |
| --- | --- | --- | --- | --- | --- | --- |
| users | 3 | 0.1333 | 103 | True | 0.9955 | True |
| users | 5 | 0.1104 | 50 | True | 0.9383 | False |
| users | 8 | 0.0986 | 38 | True | 0.7518 | False |
| items | 3 | 0.2107 | 163 | True | 1.0000 | True |
| items | 5 | 0.1751 | 156 | True | 0.9968 | False |
| items | 8 | 0.1668 | 100 | True | 0.9774 | False |
| items_with_title | 3 | 0.1541 | 163 | True | 0.9732 | True |
| items_with_title | 5 | 0.1668 | 26 | False | 0.9351 | False |
| items_with_title | 8 | 0.1304 | 26 | False | 0.7555 | False |

![تفکیک و اندازه خوشه](figures/clustering.png)

پایداری با ARI میان اجرای بذر ۴۲ و ۴۳ اندازه‌گیری می‌شود؛ یک یعنی برچسب‌بندی یکسان تا جابه‌جایی نام خوشه‌ها. Davies–Bouldin و Calinski–Harabasz نیز در clustering.csv ثبت شده‌اند. کمتربودن DB و بیشتربودن CH معمولاً مطلوب است، اما معیار انتخاب همان silhouette با قید اندازه است. این شاخص‌ها در فضاهای ویژگی متفاوت قابل تفسیر مشترک قطعی نیستند.

![نمایش دوبعدی خوشه‌ها](figures/cluster_projection.png)

PCA فقط برای نمایش است و الگوریتم در فضای کامل اجرا شده؛ همپوشانی دوبعدی دلیل کافی برای رد خوشه نیست. تعداد خوشه منتخب کاربر 3، فیلم 3 و فیلم با عنوان 3 است.

خوشه 0: 455 فیلم؛ ژانرهای غالب Drama (51%), Comedy (27%), Action (22%)؛ میانگین هموارشده تاریخی 3.65.
خوشه 1: 1045 فیلم؛ ژانرهای غالب Drama (41%), Comedy (32%), Action (14%)؛ میانگین هموارشده تاریخی 3.32.
خوشه 2: 182 فیلم؛ ژانرهای غالب Drama (35%), Comedy (25%), Romance (16%)؛ میانگین هموارشده تاریخی 3.74.

| user_cluster | age | user_history_mean | user_history_log_count | size | history_active_users | female_share |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 32.4238 | 3.1529 | 4.4826 | 151 | 151 | 0.1788 |
| 1 | 33.8740 | 3.6698 | 1.7503 | 246 | 103 | 1.0000 |
| 2 | 34.5824 | 3.6860 | 1.8136 | 546 | 237 | 0.0000 |

تعداد size شامل تمام کاربران تخصیص‌یافته است؛ history_active_users تعداد اعضای واقعاً حاضر در برازش را نشان می‌دهد. شناسه خوشه فیلم و سهم مخاطبان از هر خوشه کاربری به طبقه‌بندی و شناسه خوشه کاربر/فیلم به رگرسیون افزوده می‌شود. این ویژگی‌ها اطلاعات جدید مستقل از داده ایجاد نمی‌کنند؛ خلاصه غیرخطی ساختار موجودند و ممکن است کمک کنند یا خطا اضافه کنند.

## ۳. طبقه‌بندی محبوبیت فیلم

واحد نمونه **فیلم در یک بازه هدف آینده** است. برچسب مثبت یعنی میانگین امتیاز آن بازه >۳٫۵. برای کاهش نوسان، فیلم باید در بازه هدف حداقل پنج امتیاز داشته باشد. این فیلتر به فراوانی مشاهده در بازه هدف وابسته است و دامنه نتیجه را به همین فیلم‌ها محدود می‌کند. یک فیلم می‌تواند در آموزش و آزمون حضور داشته باشد؛ پرسش، محبوبیت آینده فیلم‌های موجود است. میانگین بازه هدف فقط برچسب است و هیچ‌گاه ویژگی نمی‌شود.

| split | eligible_items | popular_fraction | represented_ratings |
| --- | --- | --- | --- |
| train | 910 | 0.3780 | 18916 |
| validation | 812 | 0.4384 | 13844 |
| test | 789 | 0.5234 | 13781 |

الگوریتم‌ها Logistic Regression و Random Forest هستند. baseline اکثریت و **HistoricalThreshold** نیز اجرا شده‌اند؛ دومی میانگین هموارشده تاریخچه را با همان آستانه ۳٫۵ مقایسه می‌کند. این مرجع مهم است، چون مدل باید نسبت به دانستن محبوبیت گذشته ارزش افزوده داشته باشد.

پنج سطح ویژگی تعریف شده است: metadata_only فقط سال/ژانر؛ item_only همین‌ها با آمار تاریخی فیلم؛ with_audience به‌علاوه سن متوسط، سهم زنان و میانگین امتیازدهی تاریخی مخاطبان؛ with_clusters به‌علاوه خوشه فیلم و سهم خوشه‌های مخاطبان؛ with_text به‌علاوه مؤلفه‌های عنوان.

شبکه اعتبارسنجی Logistic Regression شامل C∈{0.1,1,10} و Random Forest شامل min_samples_leaf∈{3,8}، ۲۰۰ درخت و max_features=0.8 است. پارامتر هر خانواده فقط با F1-macro اعتبارسنجی در سطح with_audience انتخاب و برای **همه سطوح همان خانواده ثابت** می‌شود. بنابراین اختلاف با/بدون خوشه و متن از تغییر هم‌زمان پارامتر ناشی نمی‌شود. در نسخه‌های جدید sklearn، alpha=1/C همان منظم‌سازی را بیان می‌کند.

| model | features | accuracy | precision | recall | f1 | f1_macro |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | metadata_only | 0.6641 | 0.9205 | 0.3923 | 0.5501 | 0.6411 |
| LogisticRegression | item_only | 0.7985 | 0.8994 | 0.6925 | 0.7825 | 0.7974 |
| LogisticRegression | with_audience | 0.8048 | 0.8936 | 0.7119 | 0.7925 | 0.8041 |
| LogisticRegression | with_clusters | 0.7985 | 0.8920 | 0.6998 | 0.7843 | 0.7976 |
| LogisticRegression | with_text | 0.7909 | 0.8851 | 0.6901 | 0.7755 | 0.7899 |
| RandomForest | metadata_only | 0.6869 | 0.8144 | 0.5206 | 0.6352 | 0.6805 |
| RandomForest | item_only | 0.7909 | 0.9026 | 0.6731 | 0.7712 | 0.7893 |
| RandomForest | with_audience | 0.7782 | 0.8864 | 0.6610 | 0.7573 | 0.7765 |
| RandomForest | with_clusters | 0.7896 | 0.8896 | 0.6828 | 0.7726 | 0.7884 |
| RandomForest | with_text | 0.7909 | 0.8899 | 0.6852 | 0.7743 | 0.7897 |
| Majority | item_only | 0.4766 | 0.0000 | 0.0000 | 0.0000 | 0.3227 |
| HistoricalThreshold | item_only | 0.8137 | 0.7879 | 0.8814 | 0.8320 | 0.8114 |

مدل منتخب اعتبارسنجی **LogisticRegression/item_only** است. Accuracy سهم پاسخ‌های درست، Precision سهم محبوب‌های واقعی در پیش‌بینی‌های مثبت، Recall سهم محبوب‌های بازیابی‌شده و F1 میانگین هارمونیک Precision و Recall است. F1-macro میانگین F1 دو کلاس است و معیار انتخاب است. در جدول Precision/Recall/F1 به کلاس مثبت محبوب مربوط‌اند. مدل منتخب لزوماً بیشترین عدد آزمون را ندارد.

![ماتریس درهم‌ریختگی](figures/confusion_matrix.png)

ماتریس منتخب در confusion_matrix.csv و شمارش TN/FP/FN/TP همه مدل‌ها در all_confusion_matrices.csv ذخیره شده است. تغییر نسبت فیلم‌های محبوب میان بازه‌ها نوعی جابه‌جایی توزیع است و می‌تواند توضیح دهد چرا انتخاب اعتبارسنجی با بهترین نتیجه ظاهری آزمون یکسان نیست.

## ۴. رگرسیون امتیاز تعامل

هدف، امتیاز یک جفت کاربر–فیلم در آینده است. Ridge و HistGradientBoosting اجرا شده‌اند. شبکه Ridge برابر alpha∈{1,20,100} و شبکه تقویت گرادیانی برابر max_leaf_nodes∈{15,31} است؛ بقیه تنظیمات آن ۲۰۰ تکرار، learning_rate=0.06، min_samples_leaf=40 و L2=10 هستند. پارامتر هر خانواده با RMSE اعتبارسنجی در سطح with_users انتخاب و در تمام سطوح ثابت می‌ماند.

metadata_only فقط ویژگی ثابت فیلم است؛ item_only آمار تاریخی فیلم را هم دارد؛ with_users مشخصات جمعیتی و ترجیحات تاریخی کاربر را اضافه می‌کند؛ دو سطح بعدی خوشه و سپس متن را می‌افزایند. Mean میانگین آموزش و HistoricalMean میانگین هموارشده فیلم در تاریخچه است. پیش‌بینی‌های عددی برای RMSE/MAE به [۱،۵] محدود می‌شوند.

| model | features | rmse | mae |
| --- | --- | --- | --- |
| Ridge | metadata_only | 1.0992 | 0.9162 |
| Ridge | item_only | 1.0515 | 0.8584 |
| Ridge | with_users | 1.0522 | 0.8551 |
| Ridge | with_clusters | 1.0518 | 0.8548 |
| Ridge | with_text | 1.0515 | 0.8543 |
| HistGradientBoosting | metadata_only | 1.0766 | 0.8874 |
| HistGradientBoosting | item_only | 1.0534 | 0.8562 |
| HistGradientBoosting | with_users | 1.0504 | 0.8502 |
| HistGradientBoosting | with_clusters | 1.0497 | 0.8492 |
| HistGradientBoosting | with_text | 1.0419 | 0.8433 |
| Mean | item_only | 1.1371 | 0.9691 |
| HistoricalMean | item_only | 1.0410 | 0.8430 |

![مقایسه کنترل‌شده ویژگی‌ها](figures/regression_ablation.png)

مدل منتخب **HistGradientBoosting/with_text** است. RMSE نسبت به خطاهای بزرگ حساس‌تر است؛ MAE میانگین فاصله مطلق در واحد ستاره است. مدل‌های نظارت‌شده روی ردیف‌های آموزش ۲۰٪ و ویژگی‌های تاریخچه ۵۰٪ برازش می‌شوند؛ مدل اشتراکی روی همه ۷۰٪ نخست برازش می‌شود. بنابراین مقایسه بین این خانواده‌ها هم تفاوت الگوریتم و هم روش استفاده از داده را دربر دارد.

پارامترهای انتخاب‌شده:

| task | model | parameter | tuning_reference |
| --- | --- | --- | --- |
| classification | LogisticRegression | 0.1000 | with_audience |
| classification | RandomForest | 8.0000 | with_audience |
| regression | Ridge | 100.0000 | with_users |
| regression | HistGradientBoosting | 15.0000 | with_users |

## ۵. پیشنهاددهنده و ارزیابی رتبه‌بندی

### روش‌ها و آموزش

GlobalMean مرجع ثابت است. ItemMean میانگین فیلم را با ۱۰ مشاهده مجازی هموار می‌کند. MostPopular فیلم‌ها را با تعداد مشاهده آموزش رتبه‌بندی می‌کند؛ عدد پیش‌بینی امتیاز آن از ItemMean است، چون تعداد مشاهده واحد ستاره ندارد. Bias مدل μ+b_user+b_item با منظم‌سازی ۱۵ و ۱۵ مرحله تناوبی است.

ItemCF فیلترینگ اشتراکی مبتنی بر آیتم است. ابتدا بایاس حذف می‌شود، کسینوس بردار باقی‌مانده آیتم‌ها با ضریب n_common/(n_common+20) کاهش می‌یابد و شباهت‌های منفی حذف می‌شوند. k∈{20,40,80} همسایه مثبت نگه داشته می‌شود. پیش‌بینی baseline به‌علاوه میانگین وزنی باقی‌مانده فیلم‌هایی است که کاربر دیده؛ نبود همسایه به baseline برمی‌گردد.

ALS تجزیه ماتریس با بازخورد صریح است و تابع هدف زیر را کمینه می‌کند:

`sum_observed (rating - baseline - dot(p_user,q_item))² + λ (sum ||p_user||² + sum ||q_item||²)`

فقط خانه‌های مشاهده‌شده وارد تابع هدف‌اند؛ خانه خالی امتیاز صفر محسوب نمی‌شود. عوامل با حل تناوبی دستگاه خطی به‌روزرسانی می‌شوند. rank∈{16,32}، λ∈{2,10,30} و ۱۵ تناوب بررسی می‌شود. عامل کاربر/فیلم بدون سابقه صفر است. رتبه/منظم‌سازی/همسایگی با اعتبارسنجی انتخاب می‌شوند و در آزمون بازآموزی روی اعتبارسنجی انجام نمی‌شود.

### تعریف دقیق کاندیدها و معیارها

K=5 و امتیاز ≥۴ مرتبط است. فیلم‌های دیده‌شده در آموزش برای اعتبارسنجی و فیلم‌های دیده‌شده در آموزش+اعتبارسنجی برای آزمون حذف می‌شوند. اعتبارسنجی در آزمون فقط به‌عنوان سابقه مشاهده برای این حذف استفاده می‌شود. کاندیدها کل کاتالوگ مجازند؛ منفی نمونه‌گیری نمی‌شود. در پروتکل global، فیلم باید تا ابتدای بازه منتشر شده یا قبلاً مشاهده شده باشد؛ عنوان‌های دارای تاریخ خالی و بدون مشاهده قبلی قابل پیشنهاد نیستند. آیتم مرتبطِ هنوز در دسترس‌نبوده از مخرج بازیابی نیز حذف و تعداد آن در excluded_unavailable_relevant گزارش می‌شود. warm کاتالوگ ثابت را فرض می‌کند و محدودیت یک تاریخ جهانی ندارد.

`Precision@5 = hits / 5` و `Recall@5 = hits / number_of_eligible_relevant_items`.

Precision مخرج ثابت پنج دارد حتی اگر محدودیت کاندید کمتر از پنج پیشنهاد بدهد. Recall مخرج کل آیتم‌های مرتبط مجازِ دیده‌نشده را دارد؛ آیتم مرتبط خارج خوشه منتخب همچنان در مخرج می‌ماند. کاربر بدون آیتم مرتبط مجاز از میانگین کنار گذاشته و پوشش کاربران گزارش می‌شود. NDCG@5 ترتیب hitها را با وزن 1/log2(rank+1) می‌سنجد و HitRate@5 سهم کاربران با حداقل یک hit است. رتبه‌بندی با امتیاز خام و خطای امتیاز با نسخه محدودشده محاسبه می‌شود؛ تساوی با شناسه کوچک‌تر شکسته می‌شود.

catalog_coverage سهم فیلم‌های منحصربه‌فردِ پیشنهادشده **فقط به کاربران همان بازه ارزیابی** از کل کاتالوگ است؛ در نسخه اول این جمعیت با تمام کاربران ثبت‌شده مخلوط شده بود و اکنون اصلاح شده است. آیتم بدون بازخورد آزمون hit نیست؛ این ارزیابی آفلاین با مشکل مواجهه و بازخورد ناقص همراه است و «بدون بازخورد» الزاماً «نامرتبط» نیست.

### نتیجه جهانی: شروع سرد

جدول برای خوانایی baselineها، ItemCF/ALS منتخب RMSE اعتبارسنجی و محدودیت‌های خوشه را نشان می‌دهد؛ همه تنظیمات در CSV و جدول جامع موجودند.

| model | rmse | mae | precision_at_5 | recall_at_5 | ndcg_at_5 | ranking_users | catalog_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | 1.1292 | 0.9573 | 0.0679 | 0.0088 | 0.0873 | 212 | 0.0107 |
| ItemMean | 1.0351 | 0.8386 | 0.1453 | 0.0340 | 0.1426 | 212 | 0.0172 |
| MostPopular | 1.0351 | 0.8386 | 0.2340 | 0.0382 | 0.2569 | 212 | 0.0285 |
| Bias | 1.0444 | 0.8380 | 0.1425 | 0.0309 | 0.1329 | 212 | 0.0172 |
| ItemCF_k20 | 1.0492 | 0.8396 | 0.1330 | 0.0149 | 0.1210 | 212 | 0.1415 |
| ALS_rank16_reg10 | 1.0426 | 0.8357 | 0.1462 | 0.0243 | 0.1401 | 212 | 0.0612 |
| WithinItemCluster | 1.0492 | 0.8396 | 0.1340 | 0.0149 | 0.1218 | 212 | 0.1189 |
| WithinTextCluster | 1.0492 | 0.8396 | 0.1340 | 0.0149 | 0.1218 | 212 | 0.1201 |

در این سناریو 89.95% تعامل‌های آزمون مربوط به کاربر فاقد سابقه آموزش و 2.22% مربوط به فیلم فاقد سابقه است. انتخاب RMSE **ItemMean** و انتخاب Recall@5 **MostPopular** است. در نبود بردار کاربر، بخش شخصی مدل اشتراکی به صفر برمی‌گردد؛ موفقیت baseline در چنین شرایطی غیرعادی نیست.

### نتیجه تکمیل ترجیح: کاربران دارای سابقه

| model | rmse | mae | precision_at_5 | recall_at_5 | ndcg_at_5 | ranking_users | catalog_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | 1.2218 | 1.0139 | 0.0205 | 0.0150 | 0.0276 | 886 | 0.0113 |
| ItemMean | 1.0942 | 0.8814 | 0.0357 | 0.0205 | 0.0397 | 886 | 0.0208 |
| MostPopular | 1.0942 | 0.8814 | 0.0691 | 0.0441 | 0.0814 | 886 | 0.0273 |
| Bias | 1.0326 | 0.8258 | 0.0368 | 0.0208 | 0.0405 | 886 | 0.0190 |
| ItemCF_k80 | 1.0379 | 0.8126 | 0.0178 | 0.0072 | 0.0187 | 886 | 0.4524 |
| ALS_rank16_reg10 | 1.0223 | 0.8121 | 0.0580 | 0.0316 | 0.0659 | 886 | 0.1124 |
| WithinItemCluster | 1.0379 | 0.8126 | 0.0298 | 0.0131 | 0.0312 | 886 | 0.4132 |
| WithinTextCluster | 1.0379 | 0.8126 | 0.0293 | 0.0129 | 0.0309 | 886 | 0.4114 |

در warm سهم کاربر بدون سابقه 0.00% است. انتخاب RMSE **ALS_rank16_reg10** و انتخاب Recall@5 **MostPopular** است. این آزمایش نشان می‌دهد مدل در داشتن سابقه چه عملکردی دارد؛ اختلاف عددی با global به‌تنهایی اثبات اثر یک تغییر الگوریتم نیست.

![مقایسه دو سناریو](figures/recommendation_comparison.png)

### اثر محدودیت خوشه

برای هر کاربر، حداکثر دو خوشه **مشاهده‌شده** با بالاترین میانگین هموارشده امتیاز انتخاب می‌شوند؛ خوشه‌ای بدون سابقه به‌اشتباه ترجیح کاربر فرض نمی‌شود. کاربر کاملاً جدید محدودیت ندارد. WithinItemCluster و WithinTextCluster امتیازدهنده ItemCF منتخب را ثابت نگه می‌دارند و فقط کاندید را محدود می‌کنند؛ RMSE/MAE آن‌ها با همان امتیازدهنده برابر است. تعداد متوسط کاندید و سهم آیتم‌های مرتبط باقی‌مانده در خروجی ثبت می‌شود. چون k منتخب و اندازه خوشه‌های متنی ممکن است متفاوت باشد، اختلاف آن‌ها آزمون خالص یک متغیر متن نیست و تغییر اندازه فضای کاندید را هم شامل می‌شود.

## ۶. ویژگی متنی و مقایسه با/بدون متن

متن **فقط عنوان فیلم** است. سال چهاررقمی داخل پرانتز حذف، حروف کوچک، اعراب لاتین نرمال و نشانه‌ها پاک می‌شوند. TF-IDF تک‌واژه/دوواژه با stopword انگلیسی، min_df=2، sublinear_tf و سقف ۲۵۰۰ واژه ساخته می‌شود. واژگان واقعی 548 و تعداد مؤلفه SVD برابر 16 است؛ واریانس توضیح‌داده‌شده 13.20% است. کد و گزارش ادعای استفاده از خلاصه داستان ندارند.

مؤلفه‌ها به خوشه‌بندی فیلم و مدل‌های نظارت‌شده افزوده شده‌اند و خوشه متنی برای محدودسازی ItemCF استفاده می‌شود. در مقایسه with_clusters با with_text، پارامتر مدل و خوشه‌های قبلی ثابت‌اند؛ بنابراین فقط مؤلفه عنوان افزوده می‌شود. عنوان‌های کوتاه با کلمات خاص کم‌تکرار و کاهش بعد شدید می‌توانند سیگنال محدودی داشته باشند. نتیجه منفی نیز نتیجه معتبر آزمایش است.

## ۷. عدم‌قطعیت و تفسیر اختلاف‌ها

۱۰۰۰ bootstrap با بذر ثابت اجرا می‌شود. در طبقه‌بندی، واحد بازنمونه‌گیری فیلم و در خطای امتیاز و رتبه‌بندی، کاربر است؛ تمام تعامل‌های هر کاربر با هم بازنمونه‌گیری می‌شوند. در خطای امتیاز، RMSE تعامل‌محور از مجموع مربع خطا و تعداد تعامل‌های کاربران بازنمونه‌گیری‌شده محاسبه می‌شود، نه میانگین ساده RMSE کاربران. برای اختلاف‌ها، همان نمونه کاربران/فیلم‌ها در هر دو مدل استفاده می‌شود.

در جدول‌ها `estimate = metric_after − metric_before` است؛ برای RMSE عدد منفی و برای F1/Recall عدد مثبت مطلوب است. اگر بازه شامل صفر باشد، جهت برتری در این bootstrap روشن نیست. حتی بازه خارج صفر نیز آزمون چندگانه اصلاح‌شده، ارزیابی چندمرز زمانی یا مدرک قطعی تعمیم نیست. بازه‌ها به مدل‌های برازش‌شده مشروط‌اند و عدم‌قطعیت انتخاب مدل، تغییر زمان و بازاستفاده از آزمون را پوشش نمی‌دهند.

### اثر خوشه و متن در طبقه‌بندی

| model | reference | metric | estimate | ci_low | ci_high | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression/with_clusters | LogisticRegression/with_audience | f1_macro | -0.0065 | -0.0183 | 0.0051 | includes zero |
| LogisticRegression/with_text | LogisticRegression/with_clusters | f1_macro | -0.0077 | -0.0186 | 0.0026 | includes zero |
| RandomForest/with_clusters | RandomForest/with_audience | f1_macro | 0.0119 | -0.0013 | 0.0255 | includes zero |
| RandomForest/with_text | RandomForest/with_clusters | f1_macro | 0.0013 | -0.0092 | 0.0127 | includes zero |

### اثر کاربر، خوشه و متن در رگرسیون

| model | reference | metric | estimate | ci_low | ci_high | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge/with_users | Ridge/item_only | rmse | 0.0007 | -0.0186 | 0.0226 | includes zero |
| Ridge/with_clusters | Ridge/with_users | rmse | -0.0004 | -0.0020 | 0.0005 | includes zero |
| Ridge/with_text | Ridge/with_clusters | rmse | -0.0003 | -0.0009 | 0.0003 | includes zero |
| HistGradientBoosting/with_users | HistGradientBoosting/item_only | rmse | -0.0030 | -0.0216 | 0.0172 | includes zero |
| HistGradientBoosting/with_clusters | HistGradientBoosting/with_users | rmse | -0.0007 | -0.0032 | 0.0016 | includes zero |
| HistGradientBoosting/with_text | HistGradientBoosting/with_clusters | rmse | -0.0078 | -0.0140 | -0.0032 | excludes zero |

HistGradientBoosting/with_text در برابر HistGradientBoosting/with_clusters: rmse به اندازه 0.0078 بهبود دارد؛ بازه ۹۵٪ اختلاف [-0.0140, -0.0032] است؛ بازه شامل صفر نیست.

### ارزش افزوده نسبت به baseline تاریخی

| model | reference | metric | estimate | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression/item_only | HistoricalThreshold/item_only | f1_macro | -0.0141 | -0.0447 | 0.0155 |
| HistGradientBoosting/with_text | HistoricalMean/item_only | rmse | 0.0009 | -0.0175 | 0.0166 |

LogisticRegression/item_only در برابر HistoricalThreshold/item_only: f1_macro به اندازه 0.0141 افت دارد؛ بازه ۹۵٪ اختلاف [-0.0447, 0.0155] است؛ بازه شامل صفر است و جهت برتری روشن نیست.

HistGradientBoosting/with_text در برابر HistoricalMean/item_only: rmse به اندازه 0.0009 افت دارد؛ بازه ۹۵٪ اختلاف [-0.0175, 0.0166] است؛ بازه شامل صفر است و جهت برتری روشن نیست.

اگر baseline تاریخی قوی باشد، بهبود نسبت به مدل اکثریت/میانگین کل به‌تنهایی کافی نیست. این جدول نشان می‌دهد پیچیدگی مدل منتخب نسبت به استفاده مستقیم از تاریخچه چه ارزش افزوده‌ای در آزمون داشته است؛ برتری فقط با انتخاب اعتبارسنجی تضمین نمی‌شود.

### اختلاف‌های پیشنهاددهنده در global

| model | reference | metric | estimate | ci_low | ci_high | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| ItemMean | Bias | rmse | -0.0093 | -0.0200 | 0.0012 | includes zero |
| ALS_rank16_reg10 | MostPopular | recall_at_5 | -0.0138 | -0.0295 | 0.0030 | includes zero |
| WithinItemCluster | ItemCF_k20 | recall_at_5 | 0.0001 | 0.0000 | 0.0002 | includes zero |
| WithinTextCluster | ItemCF_k20 | recall_at_5 | 0.0001 | 0.0000 | 0.0002 | includes zero |

### اختلاف‌های پیشنهاددهنده در warm

| model | reference | metric | estimate | ci_low | ci_high | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| ALS_rank16_reg10 | Bias | rmse | -0.0103 | -0.0145 | -0.0056 | excludes zero |
| ALS_rank16_reg10 | MostPopular | recall_at_5 | -0.0125 | -0.0216 | -0.0040 | excludes zero |
| WithinItemCluster | ItemCF_k80 | recall_at_5 | 0.0059 | 0.0036 | 0.0088 | excludes zero |
| WithinTextCluster | ItemCF_k80 | recall_at_5 | 0.0056 | 0.0034 | 0.0085 | excludes zero |

ALS_rank16_reg10 در برابر Bias: rmse به اندازه 0.0103 بهبود دارد؛ بازه ۹۵٪ اختلاف [-0.0145, -0.0056] است؛ بازه شامل صفر نیست.

ALS_rank16_reg10 در برابر MostPopular: recall_at_5 به اندازه 0.0125 افت دارد؛ بازه ۹۵٪ اختلاف [-0.0216, -0.0040] است؛ بازه شامل صفر نیست.

WithinItemCluster در برابر ItemCF_k80: recall_at_5 به اندازه 0.0059 بهبود دارد؛ بازه ۹۵٪ اختلاف [0.0036, 0.0088] است؛ بازه شامل صفر نیست.

از این نتایج باید میان دو ادعا تفکیک کرد: خوشه ممکن است نسبت به همان ItemCF آزاد بهبود بدهد، در حالی که همچنان از baseline محبوبیت ضعیف‌تر باشد. هدف خطای امتیاز ALS نیز با هدف بازیابی پنج فیلم یکسان نیست.

## ۸. تحلیل خطا و خروجی نمونه

خطا برای مدل منتخب اعتبارسنجی هر مسئله به تفکیک ژانر، خوشه فیلم/کاربر، سن، جنسیت و وضعیت شروع سرد بررسی می‌شود. جدول‌های زیر گروه‌های حداقل ۳۰ مشاهده با بالاترین خطا را نشان می‌دهند. یک فیلم چندژانری می‌تواند در چند گروه قرار بگیرد؛ گروه‌ها مستقل یا جمع‌پذیر نیستند. داده کم، امتیازدهی متفاوت یا توزیع فیلم‌ها می‌توانند علت همبستگی باشند؛ از این جدول‌ها علت یا تبعیض نتیجه‌گیری نمی‌شود.

### طبقه‌بندی

| group_type | group | n | error_rate |
| --- | --- | --- | --- |
| genre | Children | 58 | 0.3276 |
| genre | Musical | 47 | 0.2766 |
| genre | Mystery | 42 | 0.2619 |
| genre | Drama | 325 | 0.2523 |
| item_cluster | 0 | 420 | 0.2238 |

### رگرسیون

| group_type | group | n | rmse | mae |
| --- | --- | --- | --- | --- |
| user_cluster | 0 | 482 | 1.2169 | 1.0952 |
| genre | Documentary | 115 | 1.2033 | 0.9975 |
| item_cluster | 1 | 3600 | 1.1303 | 0.9259 |
| age_group | 19-30 | 4900 | 1.0991 | 0.9072 |
| gender | F | 4283 | 1.0949 | 0.8904 |

### پیشنهاددهنده جهانی

| group_type | group | n | rmse | mae |
| --- | --- | --- | --- | --- |
| genre | Documentary | 115 | 1.2064 | 1.0042 |
| user_cluster | 0 | 482 | 1.1542 | 1.0286 |
| item_cluster | 1 | 3600 | 1.1344 | 0.9259 |
| age_group | 19-30 | 4900 | 1.1020 | 0.9043 |
| genre | Horror | 739 | 1.0803 | 0.8782 |

![خطا به تفکیک ژانر](figures/genre_errors.png)

### شروع سرد

| group | n | rmse | mae |
| --- | --- | --- | --- |
| cold_both | 251 | 1.2050 | 1.0119 |
| cold_item | 82 | 1.1526 | 0.9476 |
| cold_user | 13242 | 1.0278 | 0.8293 |
| warm | 1425 | 1.0631 | 0.8887 |

### نمونه خطاهای بزرگ رگرسیون

| user_id | title | rating | prediction | absolute_error |
| --- | --- | --- | --- | --- |
| 548 | Postino, Il (1994) | 1 | 4.4004 | 3.4004 |
| 161 | Hoop Dreams (1994) | 1 | 4.3954 | 3.3954 |
| 161 | Monty Python and the Holy Grail (1974) | 1 | 4.3607 | 3.3607 |
| 780 | Silence of the Lambs, The (1991) | 1 | 4.3341 | 3.3341 |
| 167 | Wrong Trousers, The (1993) | 1 | 4.3273 | 3.3273 |

این ردیف‌ها برای بررسی موردی‌اند؛ از چند نمونه منتخب نمی‌توان نرخ کلی خطا را برآورد کرد. بررسی زمان، سابقه و ژانر فیلم برای هر خطا و مقایسه گروه‌های همسان می‌تواند آزمایش بعدی باشد.

### پنج پیشنهاد در پروتکل اصلی

کاربر نمونه 294 با 89 امتیاز آموزش و میانگین 3.67 انتخاب شده است. معیار انتخاب، نزدیک‌بودن تعداد مشاهده به میانه کاربران فعال با حداقل ۳۰ امتیاز است؛ هدف آزمون و کیفیت پیشنهاد در انتخاب کاربر دخالت ندارد. این انتخاب به‌جای انتخاب کاربر بسیار پرتراکنش نسخه اول، نمونه متعارف‌تری می‌دهد.

| rank | title | genres | predicted_rating |
| --- | --- | --- | --- |
| 1 | Raiders of the Lost Ark (1981) | Action, Adventure | 4.2634 |
| 2 | Pulp Fiction (1994) | Crime, Drama | 4.0734 |
| 3 | Silence of the Lambs, The (1991) | Drama, Thriller | 4.2969 |
| 4 | Empire Strikes Back, The (1980) | Action, Adventure, Drama, Romance, Sci-Fi, War | 4.2177 |
| 5 | Back to the Future (1985) | Comedy, Sci-Fi | 3.8715 |

### پنج پیشنهاد در warm

کاربر 177 با 80 مشاهده آموزش؛ مدل رتبه‌بندی منتخب MostPopular:

| rank | title | genres | predicted_rating |
| --- | --- | --- | --- |
| 1 | Star Wars (1977) | Action, Adventure, Romance, Sci-Fi, War | 4.3172 |
| 2 | English Patient, The (1996) | Drama, Romance, War | 3.6395 |
| 3 | Jerry Maguire (1996) | Drama, Romance | 3.6678 |
| 4 | Rock, The (1996) | Action, Adventure, Thriller | 3.7671 |
| 5 | Star Trek: First Contact (1996) | Action, Adventure, Sci-Fi | 3.6489 |

پیشنهادها در مرز شروع آزمون از فیلم‌های دیده‌نشده تولید شده‌اند و رضایت واقعی را تضمین نمی‌کنند. از `python recommend.py --user-id 42 --protocol warm --k 5` می‌توان برای هر کاربر ثبت‌شده پنج پیشنهاد گرفت. این دستور از snapshot مدل ارزیابی استفاده می‌کند؛ مدل تولیدیِ بازآموزی‌شده روی کل داده نیست.

## ۹. جدول جامع مدل‌ها

| protocol | task | model | features | metric_1 | value_1 | metric_2 | value_2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| global | clustering | users | k=3 | silhouette | 0.1333 | min_cluster_size | 103.0000 |
| global | clustering | users | k=5 | silhouette | 0.1104 | min_cluster_size | 50.0000 |
| global | clustering | users | k=8 | silhouette | 0.0986 | min_cluster_size | 38.0000 |
| global | clustering | items | k=3 | silhouette | 0.2107 | min_cluster_size | 163.0000 |
| global | clustering | items | k=5 | silhouette | 0.1751 | min_cluster_size | 156.0000 |
| global | clustering | items | k=8 | silhouette | 0.1668 | min_cluster_size | 100.0000 |
| global | clustering | items_with_title | k=3 | silhouette | 0.1541 | min_cluster_size | 163.0000 |
| global | clustering | items_with_title | k=5 | silhouette | 0.1668 | min_cluster_size | 26.0000 |
| global | clustering | items_with_title | k=8 | silhouette | 0.1304 | min_cluster_size | 26.0000 |
| global | classification | LogisticRegression | metadata_only | f1_macro | 0.6411 | accuracy | 0.6641 |
| global | classification | LogisticRegression | item_only | f1_macro | 0.7974 | accuracy | 0.7985 |
| global | classification | LogisticRegression | with_audience | f1_macro | 0.8041 | accuracy | 0.8048 |
| global | classification | LogisticRegression | with_clusters | f1_macro | 0.7976 | accuracy | 0.7985 |
| global | classification | LogisticRegression | with_text | f1_macro | 0.7899 | accuracy | 0.7909 |
| global | classification | RandomForest | metadata_only | f1_macro | 0.6805 | accuracy | 0.6869 |
| global | classification | RandomForest | item_only | f1_macro | 0.7893 | accuracy | 0.7909 |
| global | classification | RandomForest | with_audience | f1_macro | 0.7765 | accuracy | 0.7782 |
| global | classification | RandomForest | with_clusters | f1_macro | 0.7884 | accuracy | 0.7896 |
| global | classification | RandomForest | with_text | f1_macro | 0.7897 | accuracy | 0.7909 |
| global | classification | Majority | item_only | f1_macro | 0.3227 | accuracy | 0.4766 |
| global | classification | HistoricalThreshold | item_only | f1_macro | 0.8114 | accuracy | 0.8137 |
| global | regression | Ridge | metadata_only | rmse | 1.0992 | mae | 0.9162 |
| global | regression | Ridge | item_only | rmse | 1.0515 | mae | 0.8584 |
| global | regression | Ridge | with_users | rmse | 1.0522 | mae | 0.8551 |
| global | regression | Ridge | with_clusters | rmse | 1.0518 | mae | 0.8548 |
| global | regression | Ridge | with_text | rmse | 1.0515 | mae | 0.8543 |
| global | regression | HistGradientBoosting | metadata_only | rmse | 1.0766 | mae | 0.8874 |
| global | regression | HistGradientBoosting | item_only | rmse | 1.0534 | mae | 0.8562 |
| global | regression | HistGradientBoosting | with_users | rmse | 1.0504 | mae | 0.8502 |
| global | regression | HistGradientBoosting | with_clusters | rmse | 1.0497 | mae | 0.8492 |
| global | regression | HistGradientBoosting | with_text | rmse | 1.0419 | mae | 0.8433 |
| global | regression | Mean | item_only | rmse | 1.1371 | mae | 0.9691 |
| global | regression | HistoricalMean | item_only | rmse | 1.0410 | mae | 0.8430 |
| global | recommender | GlobalMean | training ratings | rmse | 1.1292 | recall_at_5 | 0.0088 |
| global | recommender | ItemMean | training ratings | rmse | 1.0351 | recall_at_5 | 0.0340 |
| global | recommender | MostPopular | training ratings | rmse | 1.0351 | recall_at_5 | 0.0382 |
| global | recommender | Bias | training ratings | rmse | 1.0444 | recall_at_5 | 0.0309 |
| global | recommender | ItemCF_k20 | training ratings | rmse | 1.0492 | recall_at_5 | 0.0149 |
| global | recommender | ItemCF_k40 | training ratings | rmse | 1.0465 | recall_at_5 | 0.0204 |
| global | recommender | ItemCF_k80 | training ratings | rmse | 1.0435 | recall_at_5 | 0.0201 |
| global | recommender | ALS_rank16_reg2 | training ratings | rmse | 1.0544 | recall_at_5 | 0.0219 |
| global | recommender | ALS_rank16_reg10 | training ratings | rmse | 1.0426 | recall_at_5 | 0.0243 |
| global | recommender | ALS_rank16_reg30 | training ratings | rmse | 1.0437 | recall_at_5 | 0.0337 |
| global | recommender | ALS_rank32_reg2 | training ratings | rmse | 1.0560 | recall_at_5 | 0.0156 |
| global | recommender | ALS_rank32_reg10 | training ratings | rmse | 1.0428 | recall_at_5 | 0.0247 |
| global | recommender | ALS_rank32_reg30 | training ratings | rmse | 1.0437 | recall_at_5 | 0.0337 |
| global | recommender | WithinItemCluster | training ratings | rmse | 1.0492 | recall_at_5 | 0.0149 |
| global | recommender | WithinTextCluster | training ratings | rmse | 1.0492 | recall_at_5 | 0.0149 |
| warm | recommender_warm | GlobalMean | training ratings | rmse | 1.2218 | recall_at_5 | 0.0150 |
| warm | recommender_warm | ItemMean | training ratings | rmse | 1.0942 | recall_at_5 | 0.0205 |
| warm | recommender_warm | MostPopular | training ratings | rmse | 1.0942 | recall_at_5 | 0.0441 |
| warm | recommender_warm | Bias | training ratings | rmse | 1.0326 | recall_at_5 | 0.0208 |
| warm | recommender_warm | ItemCF_k20 | training ratings | rmse | 1.0869 | recall_at_5 | 0.0120 |
| warm | recommender_warm | ItemCF_k40 | training ratings | rmse | 1.0571 | recall_at_5 | 0.0097 |
| warm | recommender_warm | ItemCF_k80 | training ratings | rmse | 1.0379 | recall_at_5 | 0.0072 |
| warm | recommender_warm | ALS_rank16_reg2 | training ratings | rmse | 1.1227 | recall_at_5 | 0.0175 |
| warm | recommender_warm | ALS_rank16_reg10 | training ratings | rmse | 1.0223 | recall_at_5 | 0.0316 |
| warm | recommender_warm | ALS_rank16_reg30 | training ratings | rmse | 1.0298 | recall_at_5 | 0.0210 |
| warm | recommender_warm | ALS_rank32_reg2 | training ratings | rmse | 1.1655 | recall_at_5 | 0.0226 |
| warm | recommender_warm | ALS_rank32_reg10 | training ratings | rmse | 1.0249 | recall_at_5 | 0.0335 |
| warm | recommender_warm | ALS_rank32_reg30 | training ratings | rmse | 1.0297 | recall_at_5 | 0.0210 |
| warm | recommender_warm | WithinItemCluster | training ratings | rmse | 1.0379 | recall_at_5 | 0.0131 |
| warm | recommender_warm | WithinTextCluster | training ratings | rmse | 1.0379 | recall_at_5 | 0.0129 |

در خروجی CSV همه معیارهای موردنیاز، نتیجه اعتبارسنجی، تنظیمات شبکه و پیش‌بینی هر مدل ذخیره شده‌اند. silhouette، F1، RMSE و Recall به مسئله‌های متفاوت تعلق دارند و مقادیرشان قابل رتبه‌بندی مشترک نیست.

## ۱۰. نتیجه‌گیری، محدودیت و بهبود بعدی

نسخه بازبینی‌شده به‌صورت جدا نشان می‌دهد مدل برای شروع سرد و کاربران دارای سابقه چه رفتاری دارد. مقایسه‌ها با baseline تاریخی و محبوبیت، پارامترهای ثابت و بازه اختلاف همراه شده‌اند تا ادعای بهبود فقط از یک عدد کوچک نتیجه نشود. خوشه‌ها علاوه بر تفکیک با اندازه و پایداری کنترل شده‌اند و ارتباطشان با مدل‌های بعدی در جداول اختلاف سنجیده شده است. متن عنوان الزاماً برای همه مدل‌ها مفید نیست.

محدودیت‌ها شامل داده قدیمی، بازخورد ناقص، انتخاب فقط فیلم‌های دارای پنج امتیاز در طبقه‌بندی، کاتالوگ ثابت، اختلاف روش مصرف داده خانواده‌ها، ترتیب جهانی متفاوت در warm و مشاهده آزمون در نسخه قبلی‌اند. برای نتیجه تأییدی باید تنظیمات فعلی قفل و روی بازه زمانی تازه یا داده مستقل آزمایش شوند. گام‌های بعدی معقول، rolling-window، مدل ترکیبی محتوا–اشتراکی برای شروع سرد، خلاصه داستان/برچسب دارای مجوز، و سنجش تنوع/تازگی در کنار دقت است.

## بازتولید، فایل‌ها و منابع

`python run_project.py` هر دو پروتکل، جداول و گزارش را بازتولید می‌کند. `python build_pdf.py` با Chrome/Edge نسخه PDF می‌سازد. دفترچه `outputs/project.ipynb` سلول‌های واقعی بارگذاری، آماده‌سازی، آموزش، مقایسه و پیشنهاد دارد؛ برای اجرای مستقل آن، requirements-notebook.txt نصب شود. `python execute_notebook.py` همه سلول‌ها را اجرا و نتیجه را ذخیره می‌کند. `python verify_outputs.py` شاخص‌ها، مرزها، snapshotها و پیشنهادهای ذخیره‌شده را دوباره کنترل می‌کند. فایل DELIVERABLES.md تطبیق دقیق با صورت پروژه است. بذر، نسخه بسته‌ها، SHA-256 فایل‌های داده و کنترل‌ها در artifacts ثبت می‌شوند.

منبع داده: https://grouplens.org/datasets/movielens/100k/

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872

داده خام از GroupLens دریافت می‌شود و مجوز اصلی در README داده حفظ شده است. ZIP تحویل، کد و نتایج مشتق‌شده را دارد و داده خام را بازتوزیع نمی‌کند.
