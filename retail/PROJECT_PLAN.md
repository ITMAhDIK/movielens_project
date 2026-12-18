# Online Retail II — Project Plan

## Objective

Build a reproducible end-to-end data-mining study of retail transactions. The raw workbook is immutable; every cleaned table, feature, model, and report is derived from it by scripts.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Dataset source, license attribution, local download, schema and quality audit | In progress |
| 1 | EDA, cleaning policy, transaction and customer feature store | Started |
| 2 | RFM analysis and customer clustering | Planned |
| 3 | Churn / repeat-purchase classification with temporal validation | Planned |
| 4 | Customer revenue regression and uncertainty analysis | Planned |
| 5 | Market-basket analysis and product association rules | Planned |
| 6 | Product recommendation from co-purchase behavior | Planned |
| 7 | Error analysis, robustness checks, Persian report and presentation | Planned |

## Initial data policy

- Keep the original workbook unchanged and outside Git.
- Preserve cancellation and return rows in the raw/audit layer.
- For positive-sales modeling, exclude cancellation invoices (invoice ID begins with C), non-positive quantity, non-positive price, missing customer ID, and invalid invoice timestamp. Report every exclusion count.
- Revenue is Quantity multiplied by Price in GBP. It is not assumed to be net accounting revenue until return/cancellation treatment is explicitly modeled.
- Customer IDs are identifiers, not numeric magnitudes.
- Product codes are categorical identifiers; do not treat them as ordinal values.
- Missing customer IDs remain in transaction-level sales summaries but cannot be used for customer-level supervised learning.

## Evaluation guardrails

- Use chronological cutoffs, never random row splits for future-behavior targets.
- Define a feature observation window and a later label window before fitting models.
- Do not use transactions from the label window in customer features.
- Keep a final chronological holdout untouched until model and threshold selection are complete.
- Compare against simple baselines and report class imbalance, coverage, and uncertainty.
- Treat unobserved purchases as unknown, not automatically as negative preference.

## Target definitions to validate after the initial audit

1. Repeat purchase / churn risk: whether a customer places at least one valid purchase in a fixed future horizon (initial candidate: 90 days) after the feature cutoff.
2. Future monetary value: total positive-sales revenue per customer during a fixed future horizon, with a separately reported zero-purchase group.
3. Product affinity: products co-occurring in the same invoice; recommendations are evaluated only against future invoices.

These definitions are provisional until the audit confirms sufficient customers and temporal coverage in each window.
