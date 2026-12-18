# Yelp Data Mining — Project 3

**Status: dataset migration scaffold.** This branch is being adapted from the previous MovieLens 100K submission to the Yelp Open Dataset. Existing MovieLens reports, metrics, notebooks and model snapshots in the base history are legacy artifacts and must not be interpreted as Yelp results.

## Dataset

Yelp Open Dataset — business reviews, business metadata, users, check-ins and tips.

Official source: https://www.yelp.com/dataset/download

The dataset is not included in this repository. Yelp's current Data Agreement restricts redistribution and sharing, and GitHub's regular repository limits are unsuitable for the multi-gigabyte archive. Obtain the JSON archive directly from Yelp after personally reviewing and accepting the current agreement.

See [DATASET_SETUP.md](DATASET_SETUP.md) for local setup and validation.

## Intended coursework coverage

The Yelp adaptation is designed to follow the uploaded Project 3 specification:

1. Data understanding, quality checks and preparation.
2. User and business clustering using rating-history and metadata-derived features.
3. Business/product classification (e.g. high-rated vs. not high-rated), with at least two classifiers.
4. Rating regression with at least two regressors.
5. Collaborative recommendation and rating prediction, evaluated with RMSE/MAE and Precision@K/Recall@K.
6. Error analysis, model comparison, limitations and a reproducible report.
7. Text extension using review text, with an explicit comparison against non-text features.

Yelp does not provide MovieLens-style user demographics such as age and gender. The project must not invent them; user profile features will be derived from the user's historical rating/review activity only.

## Data handling

- Keep the downloaded archive, extracted JSONL files, private manifests, checkpoints and locally generated Yelp-derived data under ignored `data/private/`.
- Do not commit raw Yelp records or review text.
- Do not publish Yelp-derived data, statistics, metrics or report outputs until the current Data Agreement's disclosure/review requirements have been checked and satisfied.
- Do not use the Yelp dataset for commercial purposes.

## Environment

Python 3.11+. Install the project dependencies from `requirements.txt` after the Yelp-specific pipeline has been migrated.

## Repository history note

The main branch remains the earlier MovieLens implementation. This branch is the isolated Yelp migration workspace. Do not merge until the Yelp pipeline, tests, notebook, report and data-license review are complete.
