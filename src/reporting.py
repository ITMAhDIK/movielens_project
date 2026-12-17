"""Generate the Persian report, scientific figures, and a real executable notebook."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown
import nbformat
import numpy as np
import pandas as pd

from .data import GENRES


def md_table(frame, limit=None):
    if limit is not None:
        frame = frame.head(limit)
    def fmt(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value).replace("|", "/").replace("\n", " ")
    return "| " + " | ".join(map(str, frame.columns)) + " |\n| " + " | ".join(
        ["---"] * len(frame.columns)) + " |\n" + "\n".join(
        "| " + " | ".join(fmt(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / "figures" / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def selected_recommenders(results):
    validation = results[results.split == "validation"]
    cf = validation[validation.model.str.startswith("ItemCF")].sort_values(["rmse", "model"]).iloc[0].model
    als = validation[validation.model.str.startswith("ALS")].sort_values(["rmse", "model"]).iloc[0].model
    names = ["GlobalMean", "ItemMean", "MostPopular", "Bias", cf, als, "WithinItemCluster", "WithinTextCluster"]
    return results[(results.split == "test") & results.model.isin(names)].set_index("model").loc[names].reset_index()


def create_figures(ratings, users, items, out, global_rec, warm_rec, errors):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    ratings.rating.value_counts().sort_index().plot.bar(ax=axes[0, 0], color="#227b96")
    axes[0, 0].set(title="Rating distribution", xlabel="Stars", ylabel="Ratings")
    axes[0, 1].hist(ratings.groupby("user_id").size(), bins=35, color="#399e86")
    axes[0, 1].set(title="Ratings per user", xlabel="Ratings", ylabel="Users")
    axes[0, 2].hist(ratings.groupby("item_id").size(), bins=40, color="#be8954")
    axes[0, 2].set(title="Ratings per movie", xlabel="Ratings", ylabel="Movies")
    items[GENRES].sum().sort_values(ascending=False).head(9).plot.barh(ax=axes[1, 0], color="#227b96")
    axes[1, 0].set(title="Most common genres", xlabel="Movies")
    axes[1, 1].hist(users.age, bins=20, color="#399e86")
    axes[1, 1].set(title="User ages", xlabel="Years", ylabel="Users")
    users.gender.value_counts().plot.bar(ax=axes[1, 2], color=["#227b96", "#be8954"])
    axes[1, 2].set(title="Recorded gender", xlabel="Dataset category", ylabel="Users")
    save_figure(fig, out, "eda")

    cluster = pd.read_csv(out / "metrics" / "clustering.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for family, group in cluster.groupby("family"):
        axes[0].plot(group.k, group.silhouette, marker="o", label=family)
        axes[1].plot(group.k, group.min_cluster_size, marker="o", label=family)
    axes[0].set(xlabel="k", ylabel="Silhouette", title="Separation in each feature space")
    axes[1].set(xlabel="k", ylabel="Smallest fitted cluster", title="Check cluster size, not separation alone")
    axes[0].legend()
    save_figure(fig, out, "clustering")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, family in zip(axes, ["users", "items"]):
        frame = pd.read_csv(out / "artifacts" / (family + "_projection.csv"))
        active = frame[frame.used_for_fit]
        ax.scatter(active.pc1, active.pc2, c=active.cluster, cmap="tab10", s=15, alpha=.65)
        ax.set(title=f"{family.title()}: PCA projection (fit entities)", xlabel="PC1", ylabel="PC2")
    save_figure(fig, out, "cluster_projection")

    cm = pd.read_csv(out / "metrics" / "confusion_matrix.csv", index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(cm, cmap="Blues")
    for (row, column), value in np.ndenumerate(cm):
        ax.text(column, row, str(value), ha="center", va="center",
                color="white" if value > cm.max() * .5 else "black", fontsize=15)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Not popular", "Popular"],
           yticklabels=["Not popular", "Popular"], xlabel="Predicted", ylabel="Actual",
           title="Test confusion matrix: model selected on validation")
    save_figure(fig, out, "confusion_matrix")

    reg = pd.read_csv(out / "metrics" / "regression.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in ["Ridge", "HistGradientBoosting"]:
        group = reg[(reg.split == "test") & (reg.model == name)].set_index("features").reindex(
            ["metadata_only", "item_only", "with_users", "with_clusters", "with_text"])
        ax.plot(group.index, group.rmse, marker="o", label=name)
    ax.set(ylabel="Test RMSE", title="Controlled feature comparison: same parameters within each family")
    ax.legend()
    save_figure(fig, out, "regression_ablation")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, results, title in zip(axes, [global_rec, warm_rec], ["Global time: mostly new users", "Per-user time: known users"]):
        table = selected_recommenders(results)
        ax.barh(table.model, table.recall_at_5, color="#399e86")
        ax.set(xlabel="Recall@5", title=title)
    save_figure(fig, out, "recommendation_comparison")

    fig, ax = plt.subplots(figsize=(9, 4))
    group = errors[(errors.task == "recommender") & (errors.group_type == "genre") & (errors.n >= 50)].sort_values("rmse")
    ax.barh(group.group, group.rmse, color="#be8954")
    ax.set(xlabel="Test RMSE", title="Global-time recommender error by genre (n >= 50)")
    save_figure(fig, out, "genre_errors")


def interval_text(table, key, metric):
    row = table[(table.model == key) & (table.metric == metric) & (table.comparison == "absolute")].iloc[0]
    return f"{row.estimate:.4f} [{row.ci_low:.4f}, {row.ci_high:.4f}]"


def comparison_table(table):
    t = table[table.comparison == "after_minus_before"].copy()
    t["interpretation"] = np.where((t.ci_low <= 0) & (t.ci_high >= 0), "includes zero", "excludes zero")
    return t[["model", "reference", "metric", "estimate", "ci_low", "ci_high", "interpretation"]]


def finding(table, model, metric, reference):
    row = table[(table.model == model) & (table.metric == metric) &
                (table.reference == reference) & table.comparison.str.startswith("after_minus")].iloc[0]
    lower_better = metric == "rmse"
    gain = -row.estimate if lower_better else row.estimate
    effect = "بهبود" if gain > 0 else "افت" if gain < 0 else "بدون تغییر"
    evidence = "بازه شامل صفر است و جهت برتری روشن نیست" if row.ci_low <= 0 <= row.ci_high else "بازه شامل صفر نیست"
    return (f"{model} در برابر {reference}: {metric} به اندازه {abs(row.estimate):.4f} {effect} دارد؛ "
            f"بازه ۹۵٪ اختلاف [{row.ci_low:.4f}, {row.ci_high:.4f}] است؛ {evidence}.")


def build_report(root, ratings, users, items, splits, audit, metadata, classification,
                 class_key, class_counts, regression, reg_key, recommenders, rec_info,
                 recommendations, errors, warm_results, warm_info, warm_recommendations):
    out = root / "outputs"
    create_figures(ratings, users, items, out, recommenders, warm_results, errors)
    cluster = pd.read_csv(out / "metrics" / "clustering.csv")
    class_ci = pd.read_csv(out / "metrics" / "classification_uncertainty.csv")
    reg_ci = pd.read_csv(out / "metrics" / "regression_uncertainty.csv")
    rec_ci = pd.read_csv(out / "metrics" / "recommender_uncertainty.csv")
    warm_ci = pd.read_csv(out / "warm" / "metrics" / "recommender_uncertainty.csv")
    class_test, reg_test = [t[t.split == "test"] for t in [classification, regression]]
    split_table = pd.DataFrame([{"split": name, "ratings": len(frame), "users": frame.user_id.nunique(),
        "items": frame.item_id.nunique(), "start_UTC": pd.to_datetime(frame.timestamp.min(), unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S"),
        "end_UTC": pd.to_datetime(frame.timestamp.max(), unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S")}
        for name, frame in splits.items()])
    split_table.to_csv(out / "artifacts" / "splits.csv", index=False)
    warm_split = pd.DataFrame([{"split": name, "ratings": len(pd.read_csv(out / "warm" / "artifacts" / (name + "_pairs.csv"))),
        "users": users.user_id.nunique()} for name in ["train", "validation", "test"]])
    warm_split.to_csv(out / "warm" / "artifacts" / "splits.csv", index=False)

    comprehensive = []
    for _, row in cluster.iterrows():
        comprehensive.append({"protocol": "global", "task": "clustering", "model": row.family,
            "features": f"k={int(row.k)}", "metric_1": "silhouette", "value_1": row.silhouette,
            "metric_2": "min_cluster_size", "value_2": row.min_cluster_size})
    for task, table, first, second in [("classification", classification, "f1_macro", "accuracy"),
                                       ("regression", regression, "rmse", "mae"),
                                       ("recommender", recommenders, "rmse", "recall_at_5"),
                                       ("recommender_warm", warm_results, "rmse", "recall_at_5")]:
        for _, row in table[table.split == "test"].iterrows():
            comprehensive.append({"protocol": "warm" if task.endswith("warm") else "global", "task": task,
                "model": row.model, "features": row.get("features", "training ratings"),
                "metric_1": first, "value_1": row[first], "metric_2": second, "value_2": row[second]})
    comprehensive = pd.DataFrame(comprehensive)
    comprehensive.to_csv(out / "metrics" / "all_models.csv", index=False)
    selected = {"classification": class_key, "regression": reg_key, **rec_info, "seed": 42,
                "warm_rating_best": warm_info["rating_best"], "warm_ranking_best": warm_info["ranking_best"],
                "review_version": 2, "holdout_status": "exploratory; original test reviewed before revision"}
    (out / "metrics" / "selected_models.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    executive = pd.DataFrame([
        {"task": "Product classification", "model": class_key, "metric": "F1-macro", "test [95% CI]": interval_text(class_ci, class_key, "f1_macro")},
        {"task": "Rating regression", "model": reg_key, "metric": "RMSE", "test [95% CI]": interval_text(reg_ci, reg_key, "rmse")},
        {"task": "Rating / global time", "model": rec_info["rating_best"], "metric": "RMSE", "test [95% CI]": interval_text(rec_ci, rec_info["rating_best"], "rmse")},
        {"task": "Ranking / global time", "model": rec_info["ranking_best"], "metric": "Recall@5", "test [95% CI]": interval_text(rec_ci, rec_info["ranking_best"], "recall_at_5")},
        {"task": "Rating / per-user time", "model": warm_info["rating_best"], "metric": "RMSE", "test [95% CI]": interval_text(warm_ci, warm_info["rating_best"], "rmse")},
        {"task": "Ranking / per-user time", "model": warm_info["ranking_best"], "metric": "Recall@5", "test [95% CI]": interval_text(warm_ci, warm_info["ranking_best"], "recall_at_5")},
    ])
    executive.to_csv(out / "metrics" / "executive_summary.csv", index=False)
    supervised_baselines = pd.concat([
        class_ci[(class_ci.model == class_key) & (class_ci.comparison == "after_minus_historical_baseline")],
        reg_ci[(reg_ci.model == reg_key) & (reg_ci.comparison == "after_minus_historical_baseline")]])
    user_profiles = pd.read_csv(out / "metrics" / "user_cluster_profiles.csv")
    item_profiles = pd.read_csv(out / "metrics" / "item_cluster_profiles.csv")
    interpretations = []
    for _, row in item_profiles.iterrows():
        top = row[GENRES].astype(float).sort_values(ascending=False).head(3)
        interpretations.append(f"خوشه {int(row.item_cluster)}: {int(row['size'])} فیلم؛ ژانرهای غالب "
            f"{', '.join(f'{genre} ({value:.0%})' for genre, value in top.items())}؛ میانگین هموارشده تاریخی {row.item_history_mean:.2f}.")
    class_search = pd.read_csv(out / "metrics" / "classification_search.csv")
    reg_search = pd.read_csv(out / "metrics" / "regression_search.csv")
    tuning = pd.concat([class_search.assign(task="classification"), reg_search.assign(task="regression")])
    tuning = tuning[tuning.selected_for_variant][["task", "model", "parameter", "tuning_reference"]].drop_duplicates()
    worst_rows = {}
    for task, metric in [("classification", "error_rate"), ("regression", "rmse"), ("recommender", "rmse")]:
        frame = errors[(errors.task == task) & (errors.n >= 30) & (errors.group_type != "history_group")]
        columns = ["group_type", "group", "n", "error_rate"] if task == "classification" else ["group_type", "group", "n", "rmse", "mae"]
        worst_rows[task] = frame.sort_values(metric, ascending=False).head(5)[columns]
    cold_errors = errors[(errors.task == "recommender") & (errors.group_type == "history_group")]
    failures = pd.read_csv(out / "metrics" / "regression_predictions.csv").merge(items[["item_id", "title"]], on="item_id")
    failures["absolute_error"] = (failures.rating - failures.prediction).abs()
    failures = failures.sort_values("absolute_error", ascending=False).head(5)[["user_id", "title", "rating", "prediction", "absolute_error"]]
    failures.to_csv(out / "metrics" / "largest_regression_errors.csv", index=False, encoding="utf-8-sig")

    text = f"""# پروژه سوم درس داده‌کاوی — نسخه بازبینی‌شده

تحلیل، خوشه‌بندی، طبقه‌بندی، رگرسیون و پیشنهاد فیلم با **MovieLens 100K**

## خلاصه نتایج و دامنه ادعاها

تمام اعداد این گزارش از اجرای کد روی داده اصلی تولید شده‌اند؛ بذر تصادفی ۴۲ است. هر دو مسیر خوشه‌بندی کاربر و فیلم، حداقل دو الگوریتم برای هر مسئله نظارت‌شده، دو روش اشتراکی و آزمایش متن پیاده شده‌اند. جدول زیر مدل‌های منتخب اعتبارسنجی را نشان می‌دهد؛ بازه‌ها bootstrap صدک ۹۵٪ هستند.

{md_table(executive)}

نسخه اول از نظر پوشش خواسته‌ها کامل بود، اما ارزیابی جهانی آن عمدتاً کاربران جدید را می‌سنجید، مقیاس‌دهی متغیرهای نادر می‌توانست خوشه بسیار کوچک بسازد و دفترچه بیشتر نمایش‌دهنده نتایج بود. این نسخه، ارزیابی مستقل کاربران دارای سابقه، کنترل اندازه و پایداری خوشه، baselineهای قوی‌تر، مقایسه با تنظیمات ثابت، عدم‌قطعیت و دفترچه واقعاً قابل اجرا را اضافه می‌کند. **آزمون این داده در نسخه اول دیده شده است؛ بنابراین نتایج بازبینی‌شده اکتشافی‌اند و یک آزمون تازه و دست‌نخورده محسوب نمی‌شوند.** الگوریتم انتخاب مدل در هر اجرا فقط برچسب اعتبارسنجی را استفاده می‌کند؛ این موضوع محدودیت بازاستفاده از آزمون را از بین نمی‌برد.

## ۱. شناخت و آماده‌سازی داده

داده شامل {len(ratings):,} امتیاز ۱ تا ۵ از {len(users):,} کاربر به {len(items):,} فیلم است. چگالی ماتریس {audit['density']:.2%} و تنکی {1-audit['density']:.2%} است. تعداد جفت تکراری صفر است. شناسه‌ها، اتصال جداول، کامل‌بودن امتیازها و دامنه سن/ژانر با کنترل اجرایی بررسی شده‌اند. {audit['missing_release_dates']} تاریخ انتشار خالی وجود دارد؛ سال از عنوان و سپس میانه سال‌ها جای‌گذاری می‌شود. داده مصنوعی یا جایگزین ساخته نشده است.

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

{md_table(split_table)}

مرزها هیچ timestamp مشترکی ندارند. ویژگی‌های وابسته به هدف و خوشه‌های مسئله‌های نظارت‌شده **فقط از تاریخچه ۵۰٪ اولیه** ساخته می‌شوند. حتی امتیاز ردیف آموزش وارد ویژگی همان ردیف نمی‌شود. عنوان و مشخصات ثابت کاتالوگ از پیش معلوم فرض می‌شوند؛ TF-IDF/SVD بدون برچسب روی این کاتالوگ برازش می‌شوند. این یک فرض کاتالوگ ثابت است و تعمیم به فیلم کاملاً خارج از کاتالوگ را اندازه نمی‌گیرد.

کاربران فاقد تاریخچه، میانگین کل، تعداد صفر و ترجیح ژانری پیش‌فرض می‌گیرند. میانگین فیلم با ۱۰ مشاهده مجازی و ترجیح ژانری کاربر با ۵ مشاهده مجازی هموار می‌شود. جای‌گذاری، استانداردسازی و one-hot مدل نظارت‌شده فقط روی آموزش برازش می‌شود. شناسه خوشه متغیر دسته‌ای است و ترتیب عددی ندارد.

در پروتکل warm، timestampهای مساوی هر کاربر جدا نمی‌شوند؛ نزدیک‌ترین مرز مجاز به نسبت‌های هدف انتخاب می‌شود و هر سه بخش غیرخالی‌اند. تعداد واقعی:

{md_table(warm_split)}

تمام {len(users)} کاربر در آموزش warm سابقه دارند. ویژگی‌ها و خوشه‌های warm دوباره **فقط از آموزش همان پروتکل** ساخته می‌شوند؛ برچسب‌ها یا خوشه‌های وابسته به امتیاز نسخه جهانی وارد آموزش آن نمی‌شوند. امتیازهای سایر کاربران ممکن است بعد از آزمون یک کاربر رخ داده باشند؛ به همین دلیل warm فقط آزمایش تکمیل ترجیح است. عددهای دو پروتکل مستقیماً قابل نسبت‌دادن به تغییر الگوریتم نیستند.

## ۲. خوشه‌بندی کاربران و فیلم‌ها

بردار کاربر شامل سن، جنسیت/شغل، میانگین، انحراف معیار، log(1+تعداد امتیاز) و میانگین امتیاز به ۱۹ ژانر است. بردار فیلم شامل ژانرها، سال، میانگین هموارشده و log(1+تعداد امتیاز) است. مسیر متنی مؤلفه‌های عنوان را اضافه می‌کند.

برای جلوگیری از بزرگ‌نمایی دسته‌های نادر، متغیرهای دودویی بر انحراف معیار کوچک تقسیم نمی‌شوند. مقادیر پیوسته استاندارد و به [−۳،۳] محدود می‌شوند. بلوک پیوسته، دودویی و متن هر یک به انرژی متوسط یک نرمال می‌شوند؛ تمام مقیاس‌ها از موجودیت‌های فعال در داده برازش محاسبه می‌شوند. KMeans با ۱۵ شروع و kهای ۳،۵،۸ اجرا می‌شود. خوشه‌ای با کمتر از max(5, ceil(0.02×تعداد موجودیت فعال)) عضو پذیرفته نمی‌شود؛ سپس بیشترین silhouette میان گزینه‌های مجاز انتخاب می‌شود.

{md_table(cluster[['family', 'k', 'silhouette', 'min_cluster_size', 'acceptable_size', 'seed_stability_ari', 'selected']])}

![تفکیک و اندازه خوشه](figures/clustering.png)

پایداری با ARI میان اجرای بذر ۴۲ و ۴۳ اندازه‌گیری می‌شود؛ یک یعنی برچسب‌بندی یکسان تا جابه‌جایی نام خوشه‌ها. Davies–Bouldin و Calinski–Harabasz نیز در clustering.csv ثبت شده‌اند. کمتربودن DB و بیشتربودن CH معمولاً مطلوب است، اما معیار انتخاب همان silhouette با قید اندازه است. این شاخص‌ها در فضاهای ویژگی متفاوت قابل تفسیر مشترک قطعی نیستند.

![نمایش دوبعدی خوشه‌ها](figures/cluster_projection.png)

PCA فقط برای نمایش است و الگوریتم در فضای کامل اجرا شده؛ همپوشانی دوبعدی دلیل کافی برای رد خوشه نیست. تعداد خوشه منتخب کاربر {metadata['user_k']}، فیلم {metadata['item_k']} و فیلم با عنوان {metadata['item_text_k']} است.

{chr(10).join(interpretations)}

{md_table(user_profiles)}

تعداد size شامل تمام کاربران تخصیص‌یافته است؛ history_active_users تعداد اعضای واقعاً حاضر در برازش را نشان می‌دهد. شناسه خوشه فیلم و سهم مخاطبان از هر خوشه کاربری به طبقه‌بندی و شناسه خوشه کاربر/فیلم به رگرسیون افزوده می‌شود. این ویژگی‌ها اطلاعات جدید مستقل از داده ایجاد نمی‌کنند؛ خلاصه غیرخطی ساختار موجودند و ممکن است کمک کنند یا خطا اضافه کنند.

## ۳. طبقه‌بندی محبوبیت فیلم

واحد نمونه **فیلم در یک بازه هدف آینده** است. برچسب مثبت یعنی میانگین امتیاز آن بازه >۳٫۵. برای کاهش نوسان، فیلم باید در بازه هدف حداقل پنج امتیاز داشته باشد. این فیلتر به فراوانی مشاهده در بازه هدف وابسته است و دامنه نتیجه را به همین فیلم‌ها محدود می‌کند. یک فیلم می‌تواند در آموزش و آزمون حضور داشته باشد؛ پرسش، محبوبیت آینده فیلم‌های موجود است. میانگین بازه هدف فقط برچسب است و هیچ‌گاه ویژگی نمی‌شود.

{md_table(pd.DataFrame([{'split': split, **values} for split, values in class_counts.items()]))}

الگوریتم‌ها Logistic Regression و Random Forest هستند. baseline اکثریت و **HistoricalThreshold** نیز اجرا شده‌اند؛ دومی میانگین هموارشده تاریخچه را با همان آستانه ۳٫۵ مقایسه می‌کند. این مرجع مهم است، چون مدل باید نسبت به دانستن محبوبیت گذشته ارزش افزوده داشته باشد.

پنج سطح ویژگی تعریف شده است: metadata_only فقط سال/ژانر؛ item_only همین‌ها با آمار تاریخی فیلم؛ with_audience به‌علاوه سن متوسط، سهم زنان و میانگین امتیازدهی تاریخی مخاطبان؛ with_clusters به‌علاوه خوشه فیلم و سهم خوشه‌های مخاطبان؛ with_text به‌علاوه مؤلفه‌های عنوان.

شبکه اعتبارسنجی Logistic Regression شامل C∈{{0.1,1,10}} و Random Forest شامل min_samples_leaf∈{{3,8}}، ۲۰۰ درخت و max_features=0.8 است. پارامتر هر خانواده فقط با F1-macro اعتبارسنجی در سطح with_audience انتخاب و برای **همه سطوح همان خانواده ثابت** می‌شود. بنابراین اختلاف با/بدون خوشه و متن از تغییر هم‌زمان پارامتر ناشی نمی‌شود. در نسخه‌های جدید sklearn، alpha=1/C همان منظم‌سازی را بیان می‌کند.

{md_table(class_test[['model', 'features', 'accuracy', 'precision', 'recall', 'f1', 'f1_macro']])}

مدل منتخب اعتبارسنجی **{class_key}** است. Accuracy سهم پاسخ‌های درست، Precision سهم محبوب‌های واقعی در پیش‌بینی‌های مثبت، Recall سهم محبوب‌های بازیابی‌شده و F1 میانگین هارمونیک Precision و Recall است. F1-macro میانگین F1 دو کلاس است و معیار انتخاب است. در جدول Precision/Recall/F1 به کلاس مثبت محبوب مربوط‌اند. مدل منتخب لزوماً بیشترین عدد آزمون را ندارد.

![ماتریس درهم‌ریختگی](figures/confusion_matrix.png)

ماتریس منتخب در confusion_matrix.csv و شمارش TN/FP/FN/TP همه مدل‌ها در all_confusion_matrices.csv ذخیره شده است. تغییر نسبت فیلم‌های محبوب میان بازه‌ها نوعی جابه‌جایی توزیع است و می‌تواند توضیح دهد چرا انتخاب اعتبارسنجی با بهترین نتیجه ظاهری آزمون یکسان نیست.

## ۴. رگرسیون امتیاز تعامل

هدف، امتیاز یک جفت کاربر–فیلم در آینده است. Ridge و HistGradientBoosting اجرا شده‌اند. شبکه Ridge برابر alpha∈{{1,20,100}} و شبکه تقویت گرادیانی برابر max_leaf_nodes∈{{15,31}} است؛ بقیه تنظیمات آن ۲۰۰ تکرار، learning_rate=0.06، min_samples_leaf=40 و L2=10 هستند. پارامتر هر خانواده با RMSE اعتبارسنجی در سطح with_users انتخاب و در تمام سطوح ثابت می‌ماند.

metadata_only فقط ویژگی ثابت فیلم است؛ item_only آمار تاریخی فیلم را هم دارد؛ with_users مشخصات جمعیتی و ترجیحات تاریخی کاربر را اضافه می‌کند؛ دو سطح بعدی خوشه و سپس متن را می‌افزایند. Mean میانگین آموزش و HistoricalMean میانگین هموارشده فیلم در تاریخچه است. پیش‌بینی‌های عددی برای RMSE/MAE به [۱،۵] محدود می‌شوند.

{md_table(reg_test[['model', 'features', 'rmse', 'mae']])}

![مقایسه کنترل‌شده ویژگی‌ها](figures/regression_ablation.png)

مدل منتخب **{reg_key}** است. RMSE نسبت به خطاهای بزرگ حساس‌تر است؛ MAE میانگین فاصله مطلق در واحد ستاره است. مدل‌های نظارت‌شده روی ردیف‌های آموزش ۲۰٪ و ویژگی‌های تاریخچه ۵۰٪ برازش می‌شوند؛ مدل اشتراکی روی همه ۷۰٪ نخست برازش می‌شود. بنابراین مقایسه بین این خانواده‌ها هم تفاوت الگوریتم و هم روش استفاده از داده را دربر دارد.

پارامترهای انتخاب‌شده:

{md_table(tuning)}

## ۵. پیشنهاددهنده و ارزیابی رتبه‌بندی

### روش‌ها و آموزش

GlobalMean مرجع ثابت است. ItemMean میانگین فیلم را با ۱۰ مشاهده مجازی هموار می‌کند. MostPopular فیلم‌ها را با تعداد مشاهده آموزش رتبه‌بندی می‌کند؛ عدد پیش‌بینی امتیاز آن از ItemMean است، چون تعداد مشاهده واحد ستاره ندارد. Bias مدل μ+b_user+b_item با منظم‌سازی ۱۵ و ۱۵ مرحله تناوبی است.

ItemCF فیلترینگ اشتراکی مبتنی بر آیتم است. ابتدا بایاس حذف می‌شود، کسینوس بردار باقی‌مانده آیتم‌ها با ضریب n_common/(n_common+20) کاهش می‌یابد و شباهت‌های منفی حذف می‌شوند. k∈{{20,40,80}} همسایه مثبت نگه داشته می‌شود. پیش‌بینی baseline به‌علاوه میانگین وزنی باقی‌مانده فیلم‌هایی است که کاربر دیده؛ نبود همسایه به baseline برمی‌گردد.

ALS تجزیه ماتریس با بازخورد صریح است و تابع هدف زیر را کمینه می‌کند:

`sum_observed (rating - baseline - dot(p_user,q_item))² + λ (sum ||p_user||² + sum ||q_item||²)`

فقط خانه‌های مشاهده‌شده وارد تابع هدف‌اند؛ خانه خالی امتیاز صفر محسوب نمی‌شود. عوامل با حل تناوبی دستگاه خطی به‌روزرسانی می‌شوند. rank∈{{16,32}}، λ∈{{2,10,30}} و ۱۵ تناوب بررسی می‌شود. عامل کاربر/فیلم بدون سابقه صفر است. رتبه/منظم‌سازی/همسایگی با اعتبارسنجی انتخاب می‌شوند و در آزمون بازآموزی روی اعتبارسنجی انجام نمی‌شود.

### تعریف دقیق کاندیدها و معیارها

K=5 و امتیاز ≥۴ مرتبط است. فیلم‌های دیده‌شده در آموزش برای اعتبارسنجی و فیلم‌های دیده‌شده در آموزش+اعتبارسنجی برای آزمون حذف می‌شوند. اعتبارسنجی در آزمون فقط به‌عنوان سابقه مشاهده برای این حذف استفاده می‌شود. کاندیدها کل کاتالوگ مجازند؛ منفی نمونه‌گیری نمی‌شود. در پروتکل global، فیلم باید تا ابتدای بازه منتشر شده یا قبلاً مشاهده شده باشد؛ عنوان‌های دارای تاریخ خالی و بدون مشاهده قبلی قابل پیشنهاد نیستند. آیتم مرتبطِ هنوز در دسترس‌نبوده از مخرج بازیابی نیز حذف و تعداد آن در excluded_unavailable_relevant گزارش می‌شود. warm کاتالوگ ثابت را فرض می‌کند و محدودیت یک تاریخ جهانی ندارد.

`Precision@5 = hits / 5` و `Recall@5 = hits / number_of_eligible_relevant_items`.

Precision مخرج ثابت پنج دارد حتی اگر محدودیت کاندید کمتر از پنج پیشنهاد بدهد. Recall مخرج کل آیتم‌های مرتبط مجازِ دیده‌نشده را دارد؛ آیتم مرتبط خارج خوشه منتخب همچنان در مخرج می‌ماند. کاربر بدون آیتم مرتبط مجاز از میانگین کنار گذاشته و پوشش کاربران گزارش می‌شود. NDCG@5 ترتیب hitها را با وزن 1/log2(rank+1) می‌سنجد و HitRate@5 سهم کاربران با حداقل یک hit است. رتبه‌بندی با امتیاز خام و خطای امتیاز با نسخه محدودشده محاسبه می‌شود؛ تساوی با شناسه کوچک‌تر شکسته می‌شود.

catalog_coverage سهم فیلم‌های منحصربه‌فردِ پیشنهادشده **فقط به کاربران همان بازه ارزیابی** از کل کاتالوگ است؛ در نسخه اول این جمعیت با تمام کاربران ثبت‌شده مخلوط شده بود و اکنون اصلاح شده است. آیتم بدون بازخورد آزمون hit نیست؛ این ارزیابی آفلاین با مشکل مواجهه و بازخورد ناقص همراه است و «بدون بازخورد» الزاماً «نامرتبط» نیست.

### نتیجه جهانی: شروع سرد

جدول برای خوانایی baselineها، ItemCF/ALS منتخب RMSE اعتبارسنجی و محدودیت‌های خوشه را نشان می‌دهد؛ همه تنظیمات در CSV و جدول جامع موجودند.

{md_table(selected_recommenders(recommenders)[['model', 'rmse', 'mae', 'precision_at_5', 'recall_at_5', 'ndcg_at_5', 'ranking_users', 'catalog_coverage']])}

در این سناریو {rec_info['cold_test_user_fraction']:.2%} تعامل‌های آزمون مربوط به کاربر فاقد سابقه آموزش و {rec_info['cold_test_item_fraction']:.2%} مربوط به فیلم فاقد سابقه است. انتخاب RMSE **{rec_info['rating_best']}** و انتخاب Recall@5 **{rec_info['ranking_best']}** است. در نبود بردار کاربر، بخش شخصی مدل اشتراکی به صفر برمی‌گردد؛ موفقیت baseline در چنین شرایطی غیرعادی نیست.

### نتیجه تکمیل ترجیح: کاربران دارای سابقه

{md_table(selected_recommenders(warm_results)[['model', 'rmse', 'mae', 'precision_at_5', 'recall_at_5', 'ndcg_at_5', 'ranking_users', 'catalog_coverage']])}

در warm سهم کاربر بدون سابقه {warm_info['cold_test_user_fraction']:.2%} است. انتخاب RMSE **{warm_info['rating_best']}** و انتخاب Recall@5 **{warm_info['ranking_best']}** است. این آزمایش نشان می‌دهد مدل در داشتن سابقه چه عملکردی دارد؛ اختلاف عددی با global به‌تنهایی اثبات اثر یک تغییر الگوریتم نیست.

![مقایسه دو سناریو](figures/recommendation_comparison.png)

### اثر محدودیت خوشه

برای هر کاربر، حداکثر دو خوشه **مشاهده‌شده** با بالاترین میانگین هموارشده امتیاز انتخاب می‌شوند؛ خوشه‌ای بدون سابقه به‌اشتباه ترجیح کاربر فرض نمی‌شود. کاربر کاملاً جدید محدودیت ندارد. WithinItemCluster و WithinTextCluster امتیازدهنده ItemCF منتخب را ثابت نگه می‌دارند و فقط کاندید را محدود می‌کنند؛ RMSE/MAE آن‌ها با همان امتیازدهنده برابر است. تعداد متوسط کاندید و سهم آیتم‌های مرتبط باقی‌مانده در خروجی ثبت می‌شود. چون k منتخب و اندازه خوشه‌های متنی ممکن است متفاوت باشد، اختلاف آن‌ها آزمون خالص یک متغیر متن نیست و تغییر اندازه فضای کاندید را هم شامل می‌شود.

## ۶. ویژگی متنی و مقایسه با/بدون متن

متن **فقط عنوان فیلم** است. سال چهاررقمی داخل پرانتز حذف، حروف کوچک، اعراب لاتین نرمال و نشانه‌ها پاک می‌شوند. TF-IDF تک‌واژه/دوواژه با stopword انگلیسی، min_df=2، sublinear_tf و سقف ۲۵۰۰ واژه ساخته می‌شود. واژگان واقعی {metadata['tfidf_vocabulary_size']} و تعداد مؤلفه SVD برابر {metadata['text_svd_components']} است؛ واریانس توضیح‌داده‌شده {metadata['text_explained_variance_ratio']:.2%} است. کد و گزارش ادعای استفاده از خلاصه داستان ندارند.

مؤلفه‌ها به خوشه‌بندی فیلم و مدل‌های نظارت‌شده افزوده شده‌اند و خوشه متنی برای محدودسازی ItemCF استفاده می‌شود. در مقایسه with_clusters با with_text، پارامتر مدل و خوشه‌های قبلی ثابت‌اند؛ بنابراین فقط مؤلفه عنوان افزوده می‌شود. عنوان‌های کوتاه با کلمات خاص کم‌تکرار و کاهش بعد شدید می‌توانند سیگنال محدودی داشته باشند. نتیجه منفی نیز نتیجه معتبر آزمایش است.

## ۷. عدم‌قطعیت و تفسیر اختلاف‌ها

۱۰۰۰ bootstrap با بذر ثابت اجرا می‌شود. در طبقه‌بندی، واحد بازنمونه‌گیری فیلم و در خطای امتیاز و رتبه‌بندی، کاربر است؛ تمام تعامل‌های هر کاربر با هم بازنمونه‌گیری می‌شوند. در خطای امتیاز، RMSE تعامل‌محور از مجموع مربع خطا و تعداد تعامل‌های کاربران بازنمونه‌گیری‌شده محاسبه می‌شود، نه میانگین ساده RMSE کاربران. برای اختلاف‌ها، همان نمونه کاربران/فیلم‌ها در هر دو مدل استفاده می‌شود.

در جدول‌ها `estimate = metric_after − metric_before` است؛ برای RMSE عدد منفی و برای F1/Recall عدد مثبت مطلوب است. اگر بازه شامل صفر باشد، جهت برتری در این bootstrap روشن نیست. حتی بازه خارج صفر نیز آزمون چندگانه اصلاح‌شده، ارزیابی چندمرز زمانی یا مدرک قطعی تعمیم نیست. بازه‌ها به مدل‌های برازش‌شده مشروط‌اند و عدم‌قطعیت انتخاب مدل، تغییر زمان و بازاستفاده از آزمون را پوشش نمی‌دهند.

### اثر خوشه و متن در طبقه‌بندی

{md_table(comparison_table(class_ci))}

### اثر کاربر، خوشه و متن در رگرسیون

{md_table(comparison_table(reg_ci))}

{finding(reg_ci, 'HistGradientBoosting/with_text', 'rmse', 'HistGradientBoosting/with_clusters')}

### ارزش افزوده نسبت به baseline تاریخی

{md_table(supervised_baselines[['model', 'reference', 'metric', 'estimate', 'ci_low', 'ci_high']])}

{finding(class_ci, class_key, 'f1_macro', 'HistoricalThreshold/item_only')}

{finding(reg_ci, reg_key, 'rmse', 'HistoricalMean/item_only')}

اگر baseline تاریخی قوی باشد، بهبود نسبت به مدل اکثریت/میانگین کل به‌تنهایی کافی نیست. این جدول نشان می‌دهد پیچیدگی مدل منتخب نسبت به استفاده مستقیم از تاریخچه چه ارزش افزوده‌ای در آزمون داشته است؛ برتری فقط با انتخاب اعتبارسنجی تضمین نمی‌شود.

### اختلاف‌های پیشنهاددهنده در global

{md_table(comparison_table(rec_ci))}

### اختلاف‌های پیشنهاددهنده در warm

{md_table(comparison_table(warm_ci))}

{finding(warm_ci, warm_info['rating_best'], 'rmse', 'Bias')}

{finding(warm_ci, warm_info['best_als'], 'recall_at_5', 'MostPopular')}

{finding(warm_ci, 'WithinItemCluster', 'recall_at_5', warm_info['chosen_cf'])}

از این نتایج باید میان دو ادعا تفکیک کرد: خوشه ممکن است نسبت به همان ItemCF آزاد بهبود بدهد، در حالی که همچنان از baseline محبوبیت ضعیف‌تر باشد. هدف خطای امتیاز ALS نیز با هدف بازیابی پنج فیلم یکسان نیست.

## ۸. تحلیل خطا و خروجی نمونه

خطا برای مدل منتخب اعتبارسنجی هر مسئله به تفکیک ژانر، خوشه فیلم/کاربر، سن، جنسیت و وضعیت شروع سرد بررسی می‌شود. جدول‌های زیر گروه‌های حداقل ۳۰ مشاهده با بالاترین خطا را نشان می‌دهند. یک فیلم چندژانری می‌تواند در چند گروه قرار بگیرد؛ گروه‌ها مستقل یا جمع‌پذیر نیستند. داده کم، امتیازدهی متفاوت یا توزیع فیلم‌ها می‌توانند علت همبستگی باشند؛ از این جدول‌ها علت یا تبعیض نتیجه‌گیری نمی‌شود.

### طبقه‌بندی

{md_table(worst_rows['classification'])}

### رگرسیون

{md_table(worst_rows['regression'])}

### پیشنهاددهنده جهانی

{md_table(worst_rows['recommender'])}

![خطا به تفکیک ژانر](figures/genre_errors.png)

### شروع سرد

{md_table(cold_errors[['group', 'n', 'rmse', 'mae']])}

### نمونه خطاهای بزرگ رگرسیون

{md_table(failures)}

این ردیف‌ها برای بررسی موردی‌اند؛ از چند نمونه منتخب نمی‌توان نرخ کلی خطا را برآورد کرد. بررسی زمان، سابقه و ژانر فیلم برای هر خطا و مقایسه گروه‌های همسان می‌تواند آزمایش بعدی باشد.

### پنج پیشنهاد در پروتکل اصلی

کاربر نمونه {rec_info['sample_user']} با {rec_info['sample_user_train_ratings']} امتیاز آموزش و میانگین {rec_info['sample_user_train_mean']:.2f} انتخاب شده است. معیار انتخاب، نزدیک‌بودن تعداد مشاهده به میانه کاربران فعال با حداقل ۳۰ امتیاز است؛ هدف آزمون و کیفیت پیشنهاد در انتخاب کاربر دخالت ندارد. این انتخاب به‌جای انتخاب کاربر بسیار پرتراکنش نسخه اول، نمونه متعارف‌تری می‌دهد.

{md_table(recommendations[['rank', 'title', 'genres', 'predicted_rating']])}

### پنج پیشنهاد در warm

کاربر {warm_info['sample_user']} با {warm_info['sample_user_train_ratings']} مشاهده آموزش؛ مدل رتبه‌بندی منتخب {warm_info['ranking_best']}:

{md_table(warm_recommendations[['rank', 'title', 'genres', 'predicted_rating']])}

پیشنهادها در مرز شروع آزمون از فیلم‌های دیده‌نشده تولید شده‌اند و رضایت واقعی را تضمین نمی‌کنند. از `python recommend.py --user-id 42 --protocol warm --k 5` می‌توان برای هر کاربر ثبت‌شده پنج پیشنهاد گرفت. این دستور از snapshot مدل ارزیابی استفاده می‌کند؛ مدل تولیدیِ بازآموزی‌شده روی کل داده نیست.

## ۹. جدول جامع مدل‌ها

{md_table(comprehensive)}

در خروجی CSV همه معیارهای موردنیاز، نتیجه اعتبارسنجی، تنظیمات شبکه و پیش‌بینی هر مدل ذخیره شده‌اند. silhouette، F1، RMSE و Recall به مسئله‌های متفاوت تعلق دارند و مقادیرشان قابل رتبه‌بندی مشترک نیست.

## ۱۰. نتیجه‌گیری، محدودیت و بهبود بعدی

نسخه بازبینی‌شده به‌صورت جدا نشان می‌دهد مدل برای شروع سرد و کاربران دارای سابقه چه رفتاری دارد. مقایسه‌ها با baseline تاریخی و محبوبیت، پارامترهای ثابت و بازه اختلاف همراه شده‌اند تا ادعای بهبود فقط از یک عدد کوچک نتیجه نشود. خوشه‌ها علاوه بر تفکیک با اندازه و پایداری کنترل شده‌اند و ارتباطشان با مدل‌های بعدی در جداول اختلاف سنجیده شده است. متن عنوان الزاماً برای همه مدل‌ها مفید نیست.

محدودیت‌ها شامل داده قدیمی، بازخورد ناقص، انتخاب فقط فیلم‌های دارای پنج امتیاز در طبقه‌بندی، کاتالوگ ثابت، اختلاف روش مصرف داده خانواده‌ها، ترتیب جهانی متفاوت در warm و مشاهده آزمون در نسخه قبلی‌اند. برای نتیجه تأییدی باید تنظیمات فعلی قفل و روی بازه زمانی تازه یا داده مستقل آزمایش شوند. گام‌های بعدی معقول، rolling-window، مدل ترکیبی محتوا–اشتراکی برای شروع سرد، خلاصه داستان/برچسب دارای مجوز، و سنجش تنوع/تازگی در کنار دقت است.

## بازتولید، فایل‌ها و منابع

`python run_project.py` هر دو پروتکل، جداول و گزارش را بازتولید می‌کند. `python build_pdf.py` با Chrome/Edge نسخه PDF می‌سازد. دفترچه `outputs/project.ipynb` سلول‌های واقعی بارگذاری، آماده‌سازی، آموزش، مقایسه و پیشنهاد دارد؛ برای اجرای مستقل آن، requirements-notebook.txt نصب شود. `python execute_notebook.py` همه سلول‌ها را اجرا و نتیجه را ذخیره می‌کند. `python verify_outputs.py` شاخص‌ها، مرزها، snapshotها و پیشنهادهای ذخیره‌شده را دوباره کنترل می‌کند. فایل DELIVERABLES.md تطبیق دقیق با صورت پروژه است. بذر، نسخه بسته‌ها، SHA-256 فایل‌های داده و کنترل‌ها در artifacts ثبت می‌شوند.

منبع داده: https://grouplens.org/datasets/movielens/100k/

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872

داده خام از GroupLens دریافت می‌شود و مجوز اصلی در README داده حفظ شده است. ZIP تحویل، کد و نتایج مشتق‌شده را دارد و داده خام را بازتوزیع نمی‌کند.
"""
    write_report(out, text)
    build_notebook(root, out)
    return selected


def write_report(out, text):
    (out / "report_fa.md").write_text(text, encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    for image in (out / "figures").glob("*.png"):
        body = body.replace("figures/" + image.name,
                            "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode())
    page = """<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>پروژه داده‌کاوی — نسخه بازبینی‌شده</title>
<style>@page{size:A4;margin:16mm 13mm}*{box-sizing:border-box}
body{font-family:Tahoma,'Segoe UI',sans-serif;line-height:1.95;color:#20303d;max-width:1180px;margin:35px auto;padding:0 24px;background:white}
h1,h2,h3{color:#155c72;line-height:1.6}h1{font-size:2rem}h2{margin-top:2em;border-bottom:1px solid #cbdde1;padding-bottom:.35em}
table{direction:ltr;border-collapse:collapse;width:100%;font-size:12px;margin:20px 0;display:block;overflow-x:auto}
td,th{border:1px solid #d6dfe4;padding:6px 8px;text-align:left;overflow-wrap:anywhere}th{background:#e9f2f5}tr:nth-child(even){background:#f6f9fa}
img{display:block;max-width:100%;height:auto;margin:20px auto}code{direction:ltr;unicode-bidi:embed;background:#f0f3f5;padding:2px 5px;overflow-wrap:anywhere}
a{color:#135e96;overflow-wrap:anywhere}p{orphans:3;widows:3}
@media print{body{margin:0;padding:0;font-size:9.5pt}h1{font-size:18pt}table{display:table;font-size:6.6pt;table-layout:fixed}td,th{padding:4px}thead{display:table-header-group}tr{break-inside:avoid}h2,h3{break-after:avoid}img{max-height:190mm;break-inside:avoid}a{color:inherit;text-decoration:none}}
</style></head><body>""" + body + "</body></html>"
    (out / "report_fa.html").write_text(page, encoding="utf-8")


def build_notebook(root, out):
    """Create executable analysis cells. Outputs are produced only by a real kernel."""
    nb = nbformat.v4.new_notebook()
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    cells = []
    def md(text):
        cells.append(nbformat.v4.new_markdown_cell(text))
    def code(text):
        cells.append(nbformat.v4.new_code_cell(text))
    md("# پروژه سوم داده‌کاوی — تحلیل اجرایی\n\n"
       "این دفترچه همه گام‌ها را واقعاً اجرا می‌کند. خروجی محاسبات آن در outputs/notebook_run است و گزارش تحویلی را تغییر نمی‌دهد. "
       "برای نصب محیط: `pip install -r requirements-notebook.txt`. زمان اجرا به سخت‌افزار وابسته است. "
       "تعریف کامل پروتکل‌ها و محدودیت بازاستفاده از آزمون در report_fa.html آمده است.")
    code("import os\nfor name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:\n"
         "    os.environ.setdefault(name, '2')\n"
         "from pathlib import Path\nimport sys\nimport pandas as pd\n"
         "from IPython.display import display\n"
         "PROJECT = Path.cwd()\nif PROJECT.name == 'outputs': PROJECT = PROJECT.parent\n"
         "assert (PROJECT / 'run_project.py').exists()\n"
         "if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))\n"
         "from src.data import download_and_load, temporal_split, per_user_temporal_split, make_features\n"
         "from src.supervised import run_classification, run_regression, error_analysis\n"
         "from src.recommenders import run_recommenders\n"
         "OUT = PROJECT / 'outputs' / 'notebook_run'\n"
         "for folder in ['metrics', 'artifacts', 'figures', 'models']:\n"
         "    (OUT / folder).mkdir(parents=True, exist_ok=True)")
    md("## ۱. شناخت داده و تقسیم جهانی\n\nویژگی‌های وابسته به امتیاز فقط از history ساخته می‌شوند.")
    code("ratings, users, items, audit = download_and_load(PROJECT)\n"
         "splits = temporal_split(ratings)\n"
         "display(pd.DataFrame([{'split': s, 'ratings': len(f), 'users': f.user_id.nunique()} for s,f in splits.items()]))\n"
         "display(ratings.head())\ndisplay(users.head())\ndisplay(items[['item_id','title','year']].head())")
    code("import matplotlib.pyplot as plt\n"
         "ratings.rating.value_counts().sort_index().plot.bar(title='Rating distribution')\nplt.show()")
    md("## ۲. ویژگی و خوشه‌بندی\n\nبلوک‌های عددی و دودویی مقیاس مستقل دارند؛ خوشه‌های بیش از حد کوچک رد می‌شوند.")
    code("user_features, item_features, groups, metadata = make_features(splits['history'], users, items, OUT)\n"
         "display(pd.read_csv(OUT / 'metrics' / 'clustering.csv'))\n"
         "display(pd.read_csv(OUT / 'metrics' / 'user_cluster_profiles.csv'))")
    md("## ۳. طبقه‌بندی محبوبیت آینده فیلم\n\nدو الگوریتم، دو baseline، پنج سطح ویژگی؛ انتخاب پارامتر با اعتبارسنجی و ثابت در هر خانواده.")
    code("classification, class_key, class_test, class_counts = run_classification(splits, item_features, groups, OUT)\n"
         "print('Selected on validation:', class_key)\ndisplay(classification[classification.split == 'test'])\n"
         "display(pd.read_csv(OUT / 'metrics' / 'all_confusion_matrices.csv'))")
    md("## ۴. رگرسیون امتیاز\n\nاثر کاربر، خوشه و متن با پارامتر ثابت بررسی می‌شود.")
    code("regression, reg_key, reg_test = run_regression(splits, user_features, item_features, groups, OUT)\n"
         "print('Selected on validation:', reg_key)\ndisplay(regression[regression.split == 'test'])\n"
         "display(pd.read_csv(OUT / 'metrics' / 'regression_uncertainty.csv').query(\"comparison == 'after_minus_before'\"))")
    md("## ۵. پیشنهاددهنده در تفکیک جهانی\n\nItemCF، ALS، baselineها و محدودیت خوشه با رتبه‌بندی کل کاتالوگ مجاز مقایسه می‌شوند.")
    code("recs, rec_info, rec_test, five = run_recommenders(splits, users, items, user_features, item_features, OUT)\n"
         "display(recs[recs.split == 'test'])\ndisplay(five)\n"
         "errors = error_analysis(class_test, reg_test, rec_test, OUT)\n"
         "display(errors.query(\"task == 'recommender' and group_type == 'history_group'\"))")
    md("## ۶. ارزیابی تکمیل ترجیح کاربران دارای سابقه\n\n"
       "هر کاربر ترتیب زمانی خودش را دارد؛ ترتیب جهانی کاربران تضمین نمی‌شود. خوشه‌ها از train همین پروتکل دوباره ساخته می‌شوند.")
    code("warm_splits = per_user_temporal_split(ratings)\nWARM = OUT / 'warm'\n"
         "for folder in ['metrics', 'artifacts', 'figures', 'models']:\n"
         "    (WARM / folder).mkdir(parents=True, exist_ok=True)\n"
         "wu, wi, _, _ = make_features(warm_splits['train'], users, items, WARM)\n"
         "warm_recs, warm_info, warm_test, warm_five = run_recommenders(warm_splits, users, items, wu, wi, WARM, protocol='warm')\n"
         "display(warm_recs[warm_recs.split == 'test'])\ndisplay(warm_five)\n"
         "display(pd.read_csv(WARM / 'metrics' / 'recommender_uncertainty.csv').query(\"comparison == 'after_minus_before'\"))")
    md("## ۷. تحلیل و نتیجه\n\n"
       "مدل برتر خطای امتیاز الزاماً مدل برتر فهرست نیست. برای تفسیر اختلاف‌ها به بازه‌های زوجی، اندازه گروه‌ها و شروع سرد توجه کنید. "
       "این بازبینی پس از مشاهده آزمون نسخه اول انجام شده است؛ برای ادعای تأییدی یک آزمون تازه لازم است.")
    code("summary = pd.DataFrame([\n"
         "    {'protocol':'global','rating_model':rec_info['rating_best'],'ranking_model':rec_info['ranking_best'],'cold_user_fraction':rec_info['cold_test_user_fraction']},\n"
         "    {'protocol':'warm','rating_model':warm_info['rating_best'],'ranking_model':warm_info['ranking_best'],'cold_user_fraction':warm_info['cold_test_user_fraction']}\n"
         "])\ndisplay(summary)\nassert len(five) == 5 and len(warm_five) == 5")
    nb.cells = cells
    nbformat.validate(nb)
    nbformat.write(nb, out / "project.ipynb")
