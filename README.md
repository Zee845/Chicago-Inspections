# Group 19 Chicago food inspections

Abbas Syed Muhammad Zafar (20243120102) and Ali Md Rahmat (20243120061)  
Big Data Analytics & Application, School of Software, Yunnan University

## Open the project

Extract the whole ZIP. Keep the folder layout so Jupyter can locate the data.

- Run all cells in notebooks/Chicago_Food_Inspection_20243120102_20243120061_Pre_Policy.ipynb, then run notebooks/Chicago_Food_Inspection_20243120102_20243120061_Post_Policy.ipynb.
- The matching Python exports are in `code/` (Chicago_Food_Inspection_20243120102_20243120061_Pre_Policy.py and Chicago_Food_Inspection_20243120102_20243120061_Post_Policy.py). Run the pre-policy script before the post-policy script.
- Both period notebooks first regenerate the two cleaned CSVs from the original. Set `REBUILD_CLEANED_DATA = False` to use the included copies and their saved audit. The next stage reads the clean input for its period.
- Chapter 10 in both notebooks adds two extensions: facility risk profiles (Spark K-means on facility-years using facility type, year, community area, earlier failures, inspection type and season, with WSS, silhouette, within-cluster failure rates and named risk levels) and an improved classifier that adds more pre-visit history, community area and season. Its files are `facility_risk_*` and `improved_*` in each period folder, and `comparison_improved_models.*` in `results/`.
- Both notebooks write to the top-level `results/` folder. The two periods write into `results/before/` and `results/after/`. The post-policy run saves the cross-period comparison in `results/` itself. Change `OUTPUT_DIR` to the same location in both runs to keep a separate copy.

## Requirements

The notebook runs were checked on Windows with Python 3.13.15, Java 21 and Spark 4.2.0. The Python package versions are listed in `requirements.txt`. Run `python -m pip install -r requirements.txt` in the environment you intend to use for the notebooks. Select that environment as the Python kernel in Jupyter. On the laptop used for the project, the kernel is called **Python (Group 19 Spark, pandas 2.3.3)**. Open Jupyter from the extracted folder so relative paths resolve correctly. If a machine has limited memory, run one notebook at a time.

The Hadoop Streaming and native stateful checkpoint exercises require a compatible local Hadoop setup. The stateless Spark replay and the reference implementation of state and window calculations run with the default settings. Plotly can optionally be installed for an additional interactive flow chart.

## Data files

| File | Records | Size in bytes |
| --- | ---: | ---: |
| `data/original/Food_Inspections_20261113.csv` | 318,244 | 356,481,823 |
| `data/cleaned/food_inspections_before_2018-07-01.csv` | 172,789 | 191,189,782 |
| `data/cleaned/food_inspections_from_2018-07-01.csv` | 145,349 | 161,174,700 |

The archive has 17 original fields. The cleaner adds `date` and `year` to the period CSVs. It compares all other original fields when looking for duplicates across inspection IDs and retains all rows with placeholder license 0. The packaged cleaner keeps the first matching row in original file order so regeneration is reproducible. The cleaning audit records 106 removed records, 840 retained placeholder-license records and the date range of each period. The split uses 1 July 2018 as the first day of the post-policy period.

The public snapshot was retrieved on 13 November 2026. Study dates run from 4 January 2010 to 10 November 2026. The boundaries are in `data/geography/community_areas.geojson`. The City data portal documents the procedure change and its access terms. [Food Inspections](https://data.cityofchicago.org/d/4ijn-s7e5) · [Boundaries – Community Areas](https://data.cityofchicago.org/d/cauq-8yn6) · [City data disclaimer](https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html)

## Results and report

Open **Chicago Annual Inspection Journal** (`webapp/Chicago_Annual_Inspection_Journal.html`) in a browser to search the annual register and view the results offline. The first menu entries after the annual register show the facility risk profiles and the improved classifiers. Keep the webapp and results folders together for the two animation links.

The separate Python script `webapp/build_chicago_annual_inspection_journal.py` uses the standard library (Python 3.10 or later). It reads saved tables, charts and the clustering outputs in code cells 26 and 28 of both executed notebooks. It adds failures and inspection counts across the two parts of 2018 before computing annual rates, then checks annual totals against monthly counts and period summaries.

From the folder containing this README, run `python webapp/build_chicago_annual_inspection_journal.py --check` to rebuild in memory and verify the HTML byte for byte. To replace the HTML after saving both executed notebooks and their results, run `python webapp/build_chicago_annual_inspection_journal.py`. Neither command starts Spark or edits the notebooks.

- `results/before/facility_year.csv` and `results/after/facility_year.csv` contain scored inspections, failures and failure rates by facility type and year.
- The period folders include held-out classifier results, checks against the raw archive, maps based on the supplied Chicago boundaries, recommendations, replay output, forecasts and model diagnostics.
- `results/comparison.json` and `results/cross_policy_model_transfer.csv` contain paired-period results. The root of `results/` also includes the outcome mix, trend, map and model-transfer charts.
- `report/` contains the Word and PDF report (Chicago_Food_Inspection_20243120102_20243120061_Report).
- `results/same_establishment_policy_comparison.csv` contains the matched cohort and identifies the five establishments shown in the report.
- `presentation/` contains the PowerPoint slides (Chicago_Food_Inspection_20243120102_20243120061_Presentation.pptx, 26 slides, and Chicago_Food_Inspection_20243120102_20243120061_Presentation_v2.pptx, 18 slides with animations).
- The period folders also include classifier split scores, L1/L2 validation results, gradient-descent loss, the KNN comparison, tree confusion matrices, clustering assignments and scaling sensitivity. Each plotted comparison has supporting counts or scores.
