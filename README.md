# Chicago Inspections

Big Data Analytics & Application course project (Group 19, Yunnan University) analysing Chicago food-inspection outcomes from January 2010 to November 2026.

**Authors:** Abbas Syed Muhammad Zafar (20243120102), Ali Md Rahmat (20243120061)

## What the project does

- Compares **failure rates by facility type and year** across scored Chicago food inspections (about 273k scored visits), validating annual totals against an independent monthly count.
- Compares outcomes **before and after the July 2018 procedure change** (policy date 2018-07-01), with matched-facility and 12-month-window checks.
- Explores inspection history, seasonality and geography, then adds predictive and exploratory analyses: Spark MLlib classifiers (logistic regression, gradient-boosted trees), clustering, association rules and monthly forecasting.
- Packages the main findings in an interactive single-file web app, the **Chicago Annual Inspection Journal**.

Headline findings from the report: grocery stores had higher failure rates than restaurants every year from 2010 to 2017, with the gap narrowing from 9.6 pp (2011) to 2.1 pp (2025). The citywide failure rate was 22.18% before the July 2018 change and 22.73% afterwards, while conditional passes rose from 10.92% to 25.10% of scored visits.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Exported Python source for the two notebook pipelines (pre-policy and post-policy) |
| `notebooks/` | Jupyter notebooks with the full analysis, figures and markdown narrative |
| `results/` | Generated tables, figures and metrics: `before/`, `after/`, cross-period comparisons and `report_figures/` |
| `webapp/` | `build_chicago_annual_inspection_journal.py` and the generated `Chicago_Annual_Inspection_Journal.html` |
| `report/` | Final report (DOCX and PDF) |
| `presentation/` | Presentation slides (PPTX) |
| `data/` | `geography/community_areas.geojson` and `cleaned/cleaning_audit.json`; the large CSV tables are not committed (see below) |
| `requirements.txt` | Python dependencies (pandas, PySpark, scikit-learn, matplotlib, etc.) |

## Data

Source: City of Chicago **Food Inspections** open dataset (data.cityofchicago.org, food-inspections-ezma-7x7b), snapshot `Food_Inspections_20261113.csv` (retrieved 13 November 2026).

The three CSV tables are **not included in this repository** because each exceeds GitHub's 100 MB per-file limit. Place them at these paths to reproduce the analysis:

| File | Rows | Approx. size |
| --- | --- | --- |
| `data/original/Food_Inspections_20261113.csv` | 318,244 raw rows | 356 MB |
| `data/cleaned/food_inspections_before_2018-07-01.csv` | 172,789 rows | 191 MB |
| `data/cleaned/food_inspections_from_2018-07-01.csv` | 145,349 rows | 161 MB |

Cleaning removed 106 duplicate records (318,244 raw → 318,138 cleaned) while retaining 840 placeholder licence records; see `data/cleaned/cleaning_audit.json`. Parquet copies of each era's analysis rows (`era_rows_pandas.parquet`) are kept under `results/before/` and `results/after/`.

## Reproducing

```bash
pip install -r requirements.txt
```

1. Run the notebooks (or the exported scripts in `code/`) from the project root. They look for the raw and cleaned CSVs under `data/` and write outputs to `results/`.
2. Rebuild the web app from the saved results:

```bash
python webapp/build_chicago_annual_inspection_journal.py
```

The script aggregates the per-era result tables, asserts that annual and monthly totals agree, and writes `webapp/Chicago_Annual_Inspection_Journal.html`, which can be opened directly in a browser.

## Notes and limitations

- Comparisons describe recorded outcomes across different mixes of facilities and inspection types rather than a causal effect of the 2018 procedure change.
- The full raw data must be downloaded separately as described above; everything else needed to follow the analysis and results is in this repository.
