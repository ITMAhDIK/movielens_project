# MovieLens 100K — Data Mining Project

پروژه سوم درس داده‌کاوی: تحلیل داده، خوشه‌بندی، طبقه‌بندی، رگرسیون، سیستم پیشنهاددهنده و آزمایش ویژگی‌های متنی.

## Live project

**https://itmahdik.github.io/movielens_project/**

سایت فارسی و واکنش‌گرا شامل معرفی داده، نتایج مدل‌ها، بخش پیشنهاددهنده و صفحه/بخش مستقل نمره اضافه ویژگی‌های متنی است.

## Dataset

- MovieLens 100K (GroupLens)
- 100,000 ratings, 943 users, 1,682 movies
- Ratings: 1–5
- Source: https://grouplens.org/datasets/movielens/100k/

## Research scope

| Workstream | Methods | Evaluation |
|---|---|---|
| Data audit & EDA | Pandas, descriptive statistics | Completeness, duplicates, sparsity |
| User and item clustering | K-Means, metadata and title blocks | Silhouette, cluster size, stability |
| Classification | Logistic Regression, Random Forest | Accuracy, Precision, Recall, F1 |
| Regression | Ridge, HistGradientBoosting | RMSE, MAE |
| Recommendation | ItemCF, ALS, popularity and mean baselines | RMSE, MAE, Precision@K, Recall@K |
| Text bonus | Title cleaning, TF-IDF unigram/bigram, TruncatedSVD | Ablation comparisons with/without text |

## Text-feature bonus: important scope note

The MovieLens 100K catalog provides movie titles and genres, not plot summaries or review text. Therefore the text experiment uses **movie titles only** and does not claim to use synopses or reviews.

The pipeline:
1. Removes the four-digit release year from titles, lowercases and normalizes text, and removes punctuation.
2. Builds TF-IDF unigram/bigram features with English stop words, `min_df=2`, sublinear TF and a 2,500-feature cap.
3. Reduces the representation to 16 TruncatedSVD components (548 observed vocabulary terms; 13.20% explained variance).
4. Adds the text block to item clustering, classification and rating regression, and compares it with corresponding non-text feature sets.

The report discusses both improvements and neutral/negative results. Text is not assumed to improve every model.

## Reproducibility

- Full Persian report: [outputs/report_fa.html](outputs/report_fa.html)
- Notebook: [outputs/project.ipynb](outputs/project.ipynb)
- Source code: [src/](src/)
- Metrics: [outputs/metrics/](outputs/metrics/)
- Figures: [outputs/figures/](outputs/figures/)

Run locally (Python 3.11 recommended):

```bash
python -m pip install -r requirements.txt
python run_project.py
python -m pytest tests -q
```

The notebook can be executed separately with `requirements-notebook.txt`.

## Evaluation caveat

The report explicitly documents that the test observations had been viewed in an earlier project version. The revised comparisons are useful exploratory evidence but must not be presented as a fresh, untouched holdout. See the report for the temporal protocols, bootstrap intervals and limitations.

## License and attribution

MovieLens data is provided by GroupLens. Cite the MovieLens dataset and its documentation when presenting results.
