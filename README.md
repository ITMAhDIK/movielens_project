# Retail Intelligence Lab — Online Retail II

An end-to-end data-mining project built on the **UCI Online Retail II** dataset. The repository includes reproducible data preparation, exploratory analysis, customer segmentation, temporal prediction, market-basket analysis, product recommendations, automated tests, and a public-facing dashboard.

## Live project

The GitHub Pages site is deployed from the `feat/online-retail-ii` branch through GitHub Actions:

**https://itmahdik.github.io/movielens_project/**

If Pages has not been enabled for this repository yet, open **Settings → Pages**, choose **GitHub Actions** as the build and deployment source, save, and rerun the workflow.

## Research scope

| Workstream | Method | Evaluation / output |
|---|---|---|
| Data audit & EDA | Pandas, descriptive statistics | Quality audit, monthly sales, geography, products |
| Customer segmentation | RFM + StandardScaler + K-Means | Silhouette comparison, segment profiles |
| Repeat-purchase prediction | Random Forest classifier | Strict temporal holdout, F1, precision, recall, ROC AUC |
| Future revenue prediction | Random Forest regressor | Temporal holdout, MAE, RMSE, R², baseline MAE |
| Market basket analysis | FP-Growth + association rules | Support, confidence, lift |
| Product recommendations | Invoice-level item co-purchase | Top related products per SKU |
| Frontend | HTML, CSS, JavaScript, Chart.js | Responsive interactive GitHub Pages dashboard |

## Dataset

- **Source:** [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- **DOI:** [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D)
- **Citation:** Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
- **License:** UCI lists CC BY 4.0. Preserve attribution when redistributing or presenting derived results.

The preparation script downloads the official workbook when it is not already present. Raw input is kept under `data/raw/`; generated outputs are kept under `retail/outputs/`. Neither is intended to be manually edited.

## Run locally (Windows PowerShell)

Python 3.11 is used in CI.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r retail/requirements.txt

python retail/scripts/prepare_data.py
python -m pytest retail/tests -q
python retail/scripts/run_audit.py
python retail/scripts/run_eda.py
python retail/scripts/run_full_pipeline.py
```

The complete dashboard data is generated at `site/data/dashboard.json`. To preview the static site locally, serve the `site/` directory with any static HTTP server, for example:

```powershell
python -m http.server 8000 --directory site
```

Then open `http://localhost:8000`.

## Repository map

```text
retail/
  scripts/       dataset preparation, audit, EDA, full pipeline
  src/           data views, RFM features, EDA, modeling
  tests/         unit tests for data, features, EDA and models
  outputs/       generated local analysis artifacts (gitignored)
site/
  index.html     dashboard application
  assets/        responsive styling, charts and favicon
  data/          generated dashboard JSON (CI build output)
.github/
  workflows/     test, analysis, artifact and Pages deployment
```

## Methodology and safeguards

- Raw cancellation and return rows are retained in the audit layer.
- Positive-sales summaries exclude cancellation invoices, non-positive quantities/prices and invalid timestamps.
- Rows without a Customer ID remain eligible for transaction-level product and country summaries, but not customer-level models.
- Duplicate rows are reported, not silently deleted.
- Revenue is Quantity × Price in GBP. It is gross positive-line revenue until returns are matched to original purchases; it is not net accounting revenue.
- Predictive features use only transactions before the observation cutoff. Future labels use the subsequent 90-day horizon. Training cutoffs are separated from the final test cutoff by the label horizon.
- Customer/product identifiers are categorical keys, not ordinal quantities.
- Co-purchase rules and recommendations are associative, not causal.
- Segment names are heuristic summaries of cluster profiles, not verified customer personas.

## CI and deployment

Every push to `feat/online-retail-ii`:
1. Installs the pinned-range Python dependencies.
2. Downloads the official dataset if absent.
3. Runs all unit tests.
4. Executes the complete data-mining pipeline.
5. Uploads audit, EDA, modeling and dashboard artifacts.
6. Builds and deploys the static dashboard to GitHub Pages.

Pull requests targeting `main` run the analysis and tests but do not deploy the site. No branch is merged automatically.

## Project status

The analysis and dashboard are implemented as a reproducible pipeline. The latest workflow run is the source of truth for full-dataset model results and deployment status; no model metric should be quoted until the workflow has completed successfully.

## License and attribution

Code in this repository is provided under the MIT License unless stated otherwise. The Online Retail II dataset remains subject to its UCI attribution and CC BY 4.0 terms. See `LICENSE`.

## Web application

The interactive dashboard lives in `site/`. GitHub Actions regenerates `site/data/dashboard.json` from the full analysis pipeline on every branch push and publishes the static site through GitHub Pages. The dashboard includes an executive overview, customer segment profiles, temporal prediction metrics, association rules, SKU co-purchase recommendations, and methodology notes. Generated analysis reports are also copied into the published site.
