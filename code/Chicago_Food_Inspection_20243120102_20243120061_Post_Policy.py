#!/usr/bin/env python
# coding: utf-8

# # Chicago food inspections: From 1 July 2018
# 
# Group 19, Big Data Analytics & Application.
# 
# How did inspection outcomes and model performance differ across the July 2018 rule change? The notebook first shows how both period files are prepared, then analyzes one period. Run the pre-policy notebook first to refresh the comparison in the post-policy notebook. Both notebooks save tables and figures in the shared results folder.
# 
# Use a Python kernel with PySpark, pandas, NumPy, SciPy, scikit-learn, Matplotlib, IPython, and Java compatible with Spark.

# ## Set the run options
# 
# The notebook finds the original CSV, cleaned CSVs and community boundaries in the extracted package. Leave the paths at their defaults for a normal run. Use the same results directory for both periods.

# In[ ]:


ERA = "after"
CSV_PATH = None  # Use the packaged period CSV.
OUTPUT_DIR = None  # None saves into the results folder next to the notebooks folder.
RUN_NATIVE_DSTREAM = None  # None runs DStreams. Stateful checkpointing also needs Hadoop support on Windows.
RUN_EXTRA_CLASSIFIERS = (
    True  # Also fit a linear SVM and a small neural network
)
GEOJSON_PATH = None  # Use the packaged community boundaries.
MIN_MAP_VISITS = 300  # Same threshold and color scale in both maps.
HADOOP_STREAMING_JAR = None  # Optional. Supply the JAR path to run the real Hadoop example.
HDFS_BASE = None  # Optional writable HDFS prefix, e.g. /user/myname/food-inspections.
RUN_CHECKPOINT_EXERCISE = (
    False  # Enable where Spark can write streaming checkpoints.
)

RAW_CSV_PATH = None  # Auto-find Food_Inspections_20261113.csv, set a path, or set False to skip.
SAVE_NATIVE_SPARK_MODELS = None  # Auto-enable on compatible filesystems. Portable GBT always exports.
REBUILD_CLEANED_DATA = (
    True  # Set False to use the verified packaged CSVs.
)


# ## Clean the full dataset and split it at 1 July 2018
# 
# Two rows count as duplicates when all original fields except Inspection ID match. The cleaner keeps the first and retains every record with placeholder licence 0. It parses the inspection date and writes one file for each period. A visit on 1 July 2018 belongs to the later period. Set `REBUILD_CLEANED_DATA = False` to read the packaged files and their audit.

# In[ ]:


def clean_and_split_inspections(original_file, cleaned_directory):
    """Remove duplicate inspection records from the complete archive, then split by date."""
    from collections import Counter
    from datetime import date, datetime
    from hashlib import sha256
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import csv
    import json

    original_file = Path(original_file)
    cleaned_directory = Path(cleaned_directory)
    cleaned_directory.mkdir(parents=True, exist_ok=True)
    policy_date = date(2018, 7, 1)
    filenames = {
        "before": "food_inspections_before_2018-07-01.csv",
        "after": "food_inspections_from_2018-07-01.csv",
    }
    seen_duplicate_keys = set()
    seen_inspection_ids = set()
    counts = Counter(raw_rows=0, duplicates_removed=0, before=0, after=0, placeholder_licenses_retained=0)
    dates_by_period = {}

    with TemporaryDirectory(dir=cleaned_directory) as temporary_directory:
        temporary_path = Path(temporary_directory)
        with (
            original_file.open(encoding="utf-8-sig", newline="") as original_stream,
            (temporary_path / filenames["before"]).open("w", encoding="utf-8", newline="") as before_stream,
            (temporary_path / filenames["after"]).open("w", encoding="utf-8", newline="") as after_stream,
        ):
            original_records = csv.reader(original_stream)
            headers = next(original_records)
            if len(headers) != len(set(headers)):
                raise ValueError("The original CSV contains repeated column names.")
            inspection_id_index = headers.index("Inspection ID")
            license_index = headers.index("License #")
            date_index = headers.index("Inspection Date")
            writers = {
                "before": csv.writer(before_stream, escapechar=chr(92), doublequote=False),
                "after": csv.writer(after_stream, escapechar=chr(92), doublequote=False),
            }
            for writer in writers.values():
                writer.writerow(headers + ["date", "year"])

            for record in original_records:
                counts["raw_rows"] += 1
                if len(record) != len(headers):
                    raise ValueError(f"Unexpected number of fields on CSV line {original_records.line_num}.")
                inspection_id = record[inspection_id_index]
                if not inspection_id:
                    raise ValueError(f"Missing Inspection ID on CSV line {original_records.line_num}.")
                seen_inspection_ids.add(inspection_id)
                # License 0 is a placeholder. Keep each of these inspections.
                if record[license_index] == "0":
                    counts["placeholder_licenses_retained"] += 1
                else:
                    fields_without_id = record[:inspection_id_index] + record[inspection_id_index + 1 :]
                    duplicate_key = sha256(
                        json.dumps(fields_without_id, ensure_ascii=False).encode("utf-8")
                    ).digest()
                    if duplicate_key in seen_duplicate_keys:
                        counts["duplicates_removed"] += 1
                        continue
                    seen_duplicate_keys.add(duplicate_key)

                inspection_date = datetime.strptime(record[date_index], "%m/%d/%Y").date()
                period = "before" if inspection_date < policy_date else "after"
                writers[period].writerow(record + [inspection_date.isoformat(), inspection_date.year])
                counts[period] += 1
                first_date, last_date = dates_by_period.get(period, (inspection_date, inspection_date))
                dates_by_period[period] = (min(first_date, inspection_date), max(last_date, inspection_date))

        if counts["raw_rows"] - counts["duplicates_removed"] != counts["before"] + counts["after"]:
            raise ValueError("The raw and cleaned row counts do not reconcile.")
        if any(counts[period] == 0 for period in filenames):
            raise ValueError("Both policy periods must have at least one inspection.")
        audit = dict(
            counts,
            distinct_raw_inspection_ids=len(seen_inspection_ids),
            cleaned_rows=counts["before"] + counts["after"],
            policy_date=policy_date.isoformat(),
            cleaned_date_ranges={
                period: [day.isoformat() for day in limits] for period, limits in dates_by_period.items()
            },
        )
        (temporary_path / "cleaning_audit.json").write_text(
            json.dumps(audit, indent=2) + chr(10), encoding="utf-8"
        )
        for filename in [*filenames.values(), "cleaning_audit.json"]:
            (temporary_path / filename).replace(cleaned_directory / filename)
    return audit


import json
from pathlib import Path

starting_directory = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
package_directory = next(
    (
        directory
        for directory in (starting_directory, *starting_directory.parents)
        if (directory / "data" / "original" / "Food_Inspections_20261113.csv").is_file()
        and (directory / "data" / "geography" / "community_areas.geojson").is_file()
    ),
    None,
)
if package_directory is None:
    raise FileNotFoundError("Open this notebook from inside the extracted Group 19 submission folder.")
original_archive = package_directory / "data" / "original" / "Food_Inspections_20261113.csv"
cleaned_directory = package_directory / "data" / "cleaned"
cleaned_paths = {
    "before": cleaned_directory / "food_inspections_before_2018-07-01.csv",
    "after": cleaned_directory / "food_inspections_from_2018-07-01.csv",
}
audit_file = cleaned_directory / "cleaning_audit.json"
if REBUILD_CLEANED_DATA or not (
    audit_file.is_file() and all(path.is_file() for path in cleaned_paths.values())
):
    cleaning_audit = clean_and_split_inspections(original_archive, cleaned_directory)
else:
    cleaning_audit = json.loads(audit_file.read_text(encoding="utf-8"))

assert cleaning_audit["raw_rows"] - cleaning_audit["duplicates_removed"] == cleaning_audit["cleaned_rows"]
assert cleaning_audit["before"] + cleaning_audit["after"] == cleaning_audit["cleaned_rows"]
print(f'Original archive: {cleaning_audit["raw_rows"]:,} rows')
print(f'Duplicates removed: {cleaning_audit["duplicates_removed"]:,}')
print(f'Cleaned rows: {cleaning_audit["cleaned_rows"]:,}')
print(f'Before 1 July 2018: {cleaning_audit["before"]:,} rows')
print(f'From 1 July 2018: {cleaning_audit["after"]:,} rows')


# ### Start Spark and record the environment
# 
# Both notebooks run locally. The output identifies the input file, its byte count, the software versions and the random seed.

# In[ ]:


import json
import math
import os
import platform
import re
import sys
from collections import defaultdict, deque
from functools import reduce
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from scipy.stats import chi2_contingency
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from pyspark.sql import SparkSession, Window, functions as F

SEED = 42
CHANGE = '2018-07-01'
SCORED = ['Pass', 'Pass w/ Conditions', 'Fail']
MATCHED = {'before': ('2016-07-01', CHANGE), 'after': (CHANGE, '2020-07-01')}
VALIDATION_START, TEST_START = (
    ('2016-01-01', '2017-01-01') if ERA == 'before' else ('2024-01-01', '2025-01-01')
)
DISPLAY_ERA = 'Before 1 July 2018' if ERA == 'before' else 'From 1 July 2018'
CWD = Path.cwd()
submission_root = package_directory
output = Path(OUTPUT_DIR).expanduser() if OUTPUT_DIR else package_directory / 'results'
output = output.resolve()
output.mkdir(parents=True, exist_ok=True)
era_output = output / ERA
era_output.mkdir(exist_ok=True)
period_csv_file = Path(CSV_PATH).expanduser() if CSV_PATH else cleaned_paths[ERA]
if not period_csv_file.is_file():
    raise FileNotFoundError(period_csv_file)

os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
spark = (
    SparkSession.builder.master('local[3]')
    .appName('ChicagoInspections-' + ERA)
    .config('spark.ui.enabled', 'false')
    .config('spark.sql.shuffle.partitions', '8')
    .config('spark.sql.session.timeZone', 'UTC')
    .config('spark.sql.execution.arrow.pyspark.enabled', 'false')
    .config('spark.ui.showConsoleProgress', 'false')
    .getOrCreate()
)
spark.sparkContext.setLogLevel('ERROR')
print('Input:', period_csv_file.name, '| size:', f'{period_csv_file.stat().st_size:,}', 'bytes')
print(
    'Python',
    platform.python_version(),
    '| Spark',
    spark.version,
    '| pandas',
    pd.__version__,
    '| numpy',
    np.__version__,
    '| scipy',
    version('scipy'),
    '| scikit-learn',
    version('scikit-learn'),
    '| matplotlib',
    version('matplotlib'),
    '| seed:',
    SEED,
    '| master:',
    spark.sparkContext.master,
)
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})
COLORS = {
    'Pass': '#27856A',
    'Pass w/ Conditions': '#CA851D',
    'Fail': '#AF3F32',
    'before': '#42668B',
    'after': '#A84E24',
}
print('Results root:', output)
print('This notebook writes:', era_output)


# ## Chapter 1: The inspection question
# 
# How did scored inspection outcomes vary across facility types and years on either side of 1 July 2018? One row represents one recorded Chicago inspection.
# 
# The City snapshot retrieved on 13 November 2026 contains 318,244 records (volume). The City can add and correct inspections between downloads (velocity). Dates, categories, violation narratives and coordinates appear in the same record (variety). Duplicates, missing fields and repeat visits affect how confidently we can interpret the results (veracity). The archive and the community-area boundaries are included with the notebooks.

# ### The four Vs of this dataset
# 
# The archive has about 318,000 inspection rows, so Volume is moderate. Velocity is low because the city publishes a new snapshot, not a live stream. Variety comes from text narratives, codes, dates and coordinates. Veracity is the main concern: duplicate inspection IDs, placeholder licence numbers and changing procedure codes all affect the counts. The cleaning audit records each of these checks.

# ## Chapter 2: Hadoop, HDFS and the counting pattern
# 
# HDFS splits files into blocks on DataNodes. The NameNode tracks block locations, and DataNodes send heartbeats. Replication supports recovery and lets a scheduler place work near a block. Checksums help detect corrupted data.
# 
# A mapper could emit `((facility, year), (1, fail))` per scored visit. The shuffle brings matching keys together, and the reducer sums visits and failures. Here Spark runs that count on a local CSV. Chapter 3 prints the physical plan and includes a Hadoop Streaming example for a configured HDFS cluster.

# ## Chapter 3: Spark ingestion, transformations and actions
# 
# A violation narrative can span several lines inside a quoted CSV field. Both periods use the same parser and eligibility rules. The driver builds a graph of transformations, and SparkContext schedules tasks on the partitions. A shuffle marks a stage boundary.
# 
# An RDD represents partitioned records. The DataFrame plan below shows how Spark executes the grouped count. Actions such as `count()`, `collect()` and `toPandas()` trigger work. Caching avoids rereading visits for each analysis. This laptop uses local threads. On a cluster, YARN can allocate executors.

# ### Load and check the period data
# 
# Read the CSV with multiline fields, apply the policy-date split, and flag the three scored outcomes. Check the unique inspection IDs, date coverage and missing fields before calculating rates.

# In[ ]:


raw = (
    spark.read.option('header', True)
    .option('multiLine', True)
    .option('escape', chr(92))
    .csv(period_csv_file.resolve().as_posix())
)
required = {
    'Inspection ID',
    'Inspection Date',
    'Results',
    'Facility Type',
    'Risk',
    'Inspection Type',
    'License #',
    'Violations',
    'Latitude',
    'Longitude',
}
missing_columns = required.difference(raw.columns)
if missing_columns:
    raise ValueError(
        f'Missing inspection columns: {sorted(missing_columns)}'
    )

date_fields = [
    F.try_to_timestamp(F.col('Inspection Date'), F.lit('MM/dd/yyyy')).cast(
        'date'
    )
]
if 'date' in raw.columns:
    date_fields.insert(0, F.expr('try_cast(date as date)'))


def category(column, uppercase=False):
    trimmed = F.trim(F.col(column))
    canonical = F.upper(trimmed) if uppercase else trimmed
    return F.when(F.length(trimmed) > 0, canonical).otherwise('UNKNOWN')


prepared = raw.select(
    F.col('Inspection ID').alias('inspection_id'),
    F.coalesce(*date_fields).alias('date'),
    F.col('Results').alias('outcome'),
    F.col('Facility Type').alias('raw_facility'),
    category('Facility Type', True).alias('facility'),
    category('Risk').alias('risk'),
    category('Inspection Type').alias('inspection_type'),
    F.expr('try_cast(`License #` as long)').alias('licence'),
    F.expr('try_cast(Latitude as double)').alias('latitude'),
    F.expr('try_cast(Longitude as double)').alias('longitude'),
    F.col('Violations').alias('violations'),
).cache()
source_rows, unparsed_dates = prepared.agg(
    F.count('*'), F.count_if(F.col('date').isNull())
).first()
policy_filter = (
    F.col('date') < F.lit(CHANGE)
    if ERA == 'before'
    else F.col('date') >= F.lit(CHANGE)
)
era_rows = prepared.filter(policy_filter).cache()
scored = (
    era_rows.filter(F.col('outcome').isin(SCORED))
    .withColumn('failed', (F.col('outcome') == 'Fail').cast('int'))
    .withColumn('year', F.year('date'))
    .withColumn('month', F.month('date'))
    .withColumn('year_month', F.date_format('date', 'yyyy-MM'))
    .cache()
)
total, distinct, start, end = era_rows.agg(
    F.count('*'),
    F.countDistinct('inspection_id'),
    F.min('date'),
    F.max('date'),
).first()
if total == 0:
    raise ValueError(
        f'No rows match {DISPLAY_ERA}. Check that the CSV matches the notebook.'
    )
assert distinct == total, (
    'The cleaned input should have one unique inspection ID per record.'
)
print(
    'Source rows:',
    source_rows,
    '| unparsed_dates dates:',
    unparsed_dates,
    '| period rows:',
    total,
    '| observed dates:',
    start,
    'to',
    end,
)
quality = era_rows.agg(
    *(
        F.count_if(F.col(c).isNull()).alias(c)
        for c in (
            'raw_facility',
            'licence',
            'violations',
            'latitude',
            'longitude',
        )
    )
)
display(quality.toPandas())


# ### Group facility-year results and verify totals
# 
# Count scored visits and failures for each facility type and year. Inspect the Spark plan for the shuffle and compare the sum of grouped counts with the overall totals. The resulting CSV keeps the denominator for every rate.

# In[ ]:


# The facility-year groups must add back to all scored visits.
outcome_mix = era_rows.groupBy("outcome").count().orderBy(F.desc("count")).toPandas()
count_query = scored.groupBy("facility", "year").agg(
    F.count("*").alias("inspections"),
    F.sum("failed").alias("failures"),
)
count_query.explain()
counts_by_facility_and_year = count_query.orderBy("year", "facility").toPandas()
counts_by_facility_and_year["failure_rate"] = (
    counts_by_facility_and_year["failures"] / counts_by_facility_and_year["inspections"]
)
counts_by_facility_and_year.to_csv(era_output / "facility_year.csv", index=False)
display(outcome_mix)
display(counts_by_facility_and_year.sort_values("inspections", ascending=False).head(12))
check = scored.agg(F.count("*"), F.sum("failed")).first()
number_of_scored_inspections, number_of_failed_inspections = map(int, check)
assert (
    number_of_scored_inspections,
    number_of_failed_inspections,
) == tuple(counts_by_facility_and_year[["inspections", "failures"]].sum())
assert number_of_scored_inspections == outcome_mix.loc[outcome_mix.outcome.isin(SCORED), "count"].sum()
rate = number_of_failed_inspections / number_of_scored_inspections
print(
    f"Reconciled {len(counts_by_facility_and_year)} facility-year groups: {number_of_failed_inspections:,}/{number_of_scored_inspections:,} = {rate:.2%}."
)
yearly = counts_by_facility_and_year.groupby("year")[["inspections", "failures"]].sum().reset_index()
yearly["rate"] = yearly.failures / yearly.inspections
yearly["margin_95"] = 1.96 * np.sqrt(yearly.rate * (1 - yearly.rate) / yearly.inspections)
display(yearly.round(4))


# ### How precisely is the period failure share measured?
# 
# Each scored inspection contributes once. The standard error below treats visits as independent. Repeat inspections at one establishment can make this interval too narrow. The archive covers recorded visits, so the interval also depends on how inspections were scheduled.

# In[ ]:


p = number_of_failed_inspections / number_of_scored_inspections
se = np.sqrt(p * (1 - p) / number_of_scored_inspections)
period_precision = pd.DataFrame([dict(scored=number_of_scored_inspections, failures=number_of_failed_inspections, rate=p, standard_error=se, margin_95=1.96*se, lower_95=p-1.96*se, upper_95=p+1.96*se)])
period_precision.to_csv(era_output/'period_precision.csv', index=False)
print(f'{original_archive.name}: {original_archive.stat().st_size / 2**20:.1f} MiB, {cleaning_audit["raw_rows"]:,} archived inspection records.')
display(period_precision.round(5))


# ### Check cleaning and duplicate sensitivity against the raw input
# 
# If the original raw export is present, compare all original fields except Inspection ID and retain placeholder licence rows. Compare the scored counts and failure rates before and after deduplication, then reconcile them with this notebook’s supplied cleaned CSV. Set RAW_CSV_PATH to False to skip the audit.

# In[ ]:


if RAW_CSV_PATH is False:
    raw_inspection_file = None
elif RAW_CSV_PATH:
    raw_inspection_file = Path(RAW_CSV_PATH).expanduser()
    if not raw_inspection_file.is_file():
        raise FileNotFoundError(raw_inspection_file)
else:
    raw_inspection_file = next(
        (
            candidate
            for candidate in (
                original_archive,
                submission_root / 'Food_Inspections_20261113.csv',
                CWD / 'Food_Inspections_20261113.csv',
                period_csv_file.parent
                / 'Food_Inspections_20261113.csv',
            )
            if candidate.is_file()
        ),
        None,
    )

if raw_inspection_file is None:
    print(
        'Raw duplicate sensitivity is optional. Set RAW_CSV_PATH to the original raw inspection CSV to run it.'
    )
else:
    untouched = (
        spark.read.option('header', True)
        .option('multiLine', True)
        .option('escape', '"')
        .csv(raw_inspection_file.resolve().as_posix())
    )
    assert {
        'Inspection ID',
        'License #',
        'Inspection Date',
        'Results',
    }.issubset(untouched.columns)
    duplicate_comparison_columns = [
        c for c in untouched.columns if c != 'Inspection ID'
    ]
    originals = untouched.agg(
        F.count('*'), F.countDistinct('Inspection ID')
    ).first()
    exact_rows = untouched.dropDuplicates().count()
    zero_license = untouched.filter(F.col('License #') == '0')
    deduplicated = (
        untouched.filter(
            F.coalesce(F.col('License #'), F.lit('')) != '0'
        )
        .dropDuplicates(duplicate_comparison_columns)
        .unionByName(zero_license)
    )

    def audit_years(frame):
        dated = frame.select(
            F.try_to_timestamp('Inspection Date', F.lit('MM/dd/yyyy'))
            .cast('date')
            .alias('date'),
            F.col('Results').alias('outcome'),
        )
        whole_years = dated.filter(
            (F.col('date') >= str(start)) & (F.col('date') <= str(end))
        )
        return (
            whole_years.filter(F.col('outcome').isin(SCORED))
            .groupBy(F.year('date').alias('year'))
            .agg(
                F.count('*').alias('inspections'),
                F.sum((F.col('outcome') == 'Fail').cast('int')).alias(
                    'failures'
                ),
            )
            .toPandas()
            .sort_values('year')
        )

    print(
        f'Original archive: {originals[0]:,} rows, {originals[1]:,} distinct IDs, '
        f'{originals[0]-exact_rows:,} exact duplicates, {originals[0]-deduplicated.count():,} removed by the project rule.'
    )
    counts_with_duplicates, counts_without_duplicates = audit_years(
        untouched
    ), audit_years(deduplicated)
    audit = counts_with_duplicates.merge(
        counts_without_duplicates,
        on='year',
        how='outer',
        suffixes=('_duplicates_kept', '_duplicates_removed'),
    )
    audit = audit.merge(
        yearly[['year', 'inspections', 'failures']].rename(
            columns={
                'inspections': 'inspections_supplied',
                'failures': 'failures_supplied',
            }
        ),
        on='year',
        how='outer',
    )
    for label in ('duplicates_kept', 'duplicates_removed', 'supplied'):
        audit['failure_rate_' + label] = (
            audit['failures_' + label] / audit['inspections_' + label]
        )
    audit['dedup_change_pp'] = 100 * (
        audit.failure_rate_duplicates_removed
        - audit.failure_rate_duplicates_kept
    )
    audit['supplied_counts_agree'] = (
        audit.inspections_duplicates_removed
        == audit.inspections_supplied
    ) & (audit.failures_duplicates_removed == audit.failures_supplied)
    audit.to_csv(
        era_output / 'raw_duplicate_sensitivity.csv', index=False
    )
    display(audit.round(4))
    if not audit.supplied_counts_agree.all():
        print(
            'The deduplicated raw counts and supplied counts differ. Check snapshot dates, data provenance and filters.'
        )
    else:
        print(
            'The deduplicated raw counts match the supplied cleaned input in every year.'
        )


# ### Repeat the count with Hadoop Streaming
# 
# This optional exercise needs a Hadoop client, a Streaming JAR, an HDFS path and Python on workers. It sends only facility type, year and the failure indicator to a new HDFS folder and checks each Hadoop count against Spark.

# In[ ]:


if HADOOP_STREAMING_JAR:
    import subprocess
    from tempfile import TemporaryDirectory
    from uuid import uuid4

    jar = Path(HADOOP_STREAMING_JAR).expanduser().resolve()
    if not jar.is_file() or not HDFS_BASE:
        raise ValueError('Provide the Hadoop Streaming JAR and a writable HDFS_BASE prefix.')
    prefix = HDFS_BASE.rstrip('/') + f'/group19-{ERA}-{uuid4().hex[:10]}'
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        data_file = work / 'scored.jsonl'
        (scored.select('facility','year','failed').toPandas()
         .to_json(data_file, orient='records', lines=True, force_ascii=False))
        mapper = work / 'mapper.py'
        mapper.write_text('''import json, sys
for line in sys.stdin:
    row = json.loads(line)
    key = json.dumps([row["facility"], row["year"]])
    print(key, row["failed"], sep=chr(9))
''', encoding='utf-8')
        reducer = work / 'reducer.py'
        reducer.write_text('''import itertools, sys
pairs = (line.rstrip(chr(10)).split(chr(9),1) for line in sys.stdin)
for key, rows in itertools.groupby(pairs, key=lambda row: row[0]):
    values = [int(row[1]) for row in rows]
    print(key, len(values), sum(values), sep=chr(9))
''', encoding='utf-8')
        subprocess.run(['hdfs','dfs','-mkdir','-p',prefix], check=True)
        subprocess.run(['hdfs','dfs','-put',str(data_file),prefix+'/input.jsonl'], check=True)
        subprocess.run(['hadoop','jar',str(jar),'-files',f'{mapper.as_uri()},{reducer.as_uri()}',
                        '-input',prefix+'/input.jsonl','-output',prefix+'/counts',
                        '-mapper','python3 mapper.py','-reducer','python3 reducer.py'], check=True)
        result = subprocess.run(['hdfs','dfs','-cat',prefix+'/counts/part-*'],
                                check=True, capture_output=True, encoding='utf-8')
        actual = {}
        for line in result.stdout.splitlines():
            key, count, fails = line.split(chr(9))
            actual[tuple(json.loads(key))] = (int(count), int(fails))
        reference = {(row.facility,int(row.year)):(int(row.inspections),int(row.failures))
                     for row in counts_by_facility_and_year.itertuples()}
        assert actual == reference
        print(f'All {len(actual):,} Hadoop results match the Spark aggregates. HDFS output: {prefix}/counts')
else:
    print('Optional HDFS exercise. Configure HADOOP_STREAMING_JAR and HDFS_BASE on a Hadoop cluster to run the job.')


# ## Chapter 4: The MLlib pipeline
# 
# Train the encoders, scalers and models on earlier inspections. Use a later validation period to choose settings, then evaluate on the held-out period. The feature vector includes calendar fields, inspection type, risk, facility type and history from strictly earlier dates. Today's violation text and outcome are excluded.
# 
# A classifier learns from labeled visits. Chapter 6 groups facility profiles without labels. In Spark an Estimator fits training rows and returns a Transformer. Applying that fitted pipeline to later visits keeps their category frequencies and scaling statistics out of training.

# ### Prepare the time split and fit preprocessing
# 
# Build licence history from earlier dates and split visits chronologically. Fit the categorical encoding and scaling on the training set, then reuse those fitted stages for validation and test.

# In[ ]:


# Visits on the same date cannot supply history for one another.
from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    GBTClassifier,
    LinearSVC,
    LogisticRegression,
    MultilayerPerceptronClassifier,
    RandomForestClassifier,
)
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler

daily = (
    scored.filter(F.col('licence') > 0)
    .groupBy('licence', 'date')
    .agg(F.count('*').alias('daily_count'), F.sum('failed').alias('daily_failed'))
)
earlier = (
    Window.partitionBy('licence').orderBy(
        'date').rowsBetween(Window.unboundedPreceding, -1)
)
history = daily.select(
    'licence',
    'date',
    F.coalesce(F.sum('daily_count').over(earlier),
               F.lit(0)).alias('prior_count'),
    F.coalesce(F.sum('daily_failed').over(earlier),
               F.lit(0)).alias('prior_failed'),
)
features = (
    scored.select('licence', 'date', 'facility', 'risk',
                  'inspection_type', 'month', 'failed')
    .join(history, ['licence', 'date'], 'left')
    .fillna(0, ['prior_count', 'prior_failed'])
    .withColumn(
        'prior_rate',
        F.when(
            F.col('prior_count') > 0, F.col(
                'prior_failed') / F.col('prior_count')
        ).otherwise(0.0),
    )
    .withColumn('log_prior_count', F.log1p('prior_count'))
    .withColumn('label', F.col('failed').cast('double'))
    .drop('licence', 'failed', 'prior_failed', 'prior_count')
    .cache()
)
training = features.filter(F.col('date') < VALIDATION_START)
validation = features.filter(
    (F.col('date') >= VALIDATION_START) & (F.col('date') < TEST_START)
)
test = features.filter(F.col('date') >= TEST_START)
categories = ['facility', 'risk', 'inspection_type']
indexed = [c + '_index' for c in categories]
encoded = [c + '_vector' for c in categories]
preprocess = Pipeline(
    stages=[
        *[
            StringIndexer(inputCol=c, outputCol=i, handleInvalid='keep')
            for c, i in zip(categories, indexed)
        ],
        OneHotEncoder(inputCols=indexed, outputCols=encoded,
                      handleInvalid='keep'),
        VectorAssembler(
            inputCols=encoded + ['month', 'log_prior_count', 'prior_rate'],
            outputCol='features',
        ),
        StandardScaler(
            inputCol='features', outputCol='scaled_features', withMean=False, withStd=True
        ),
    ]
).fit(training)
fit_data, validation_data, test_data = [
    preprocess.transform(block).select(
        'label', 'features', 'scaled_features').cache()
    for block in (training, validation, test)
]
split_sizes = [block.count()
               for block in (fit_data, validation_data, test_data)]
assert all(split_sizes) and sum(split_sizes) == number_of_scored_inspections
print('Train / validation / test:', split_sizes)


# ### Store the features in Parquet and LIBSVM
# 
# Parquet keeps the column types and compresses the data. LIBSVM is a sparse text format that many model tools read. Both examples use a small sample of the training features so the run stays short. The file sizes show how much each format keeps.

# In[ ]:


parquet_path = (era_output / 'era_rows.parquet').resolve()
csv_rows = era_rows.count()
try:
    era_rows.write.mode('overwrite').parquet(parquet_path.as_posix())
    parquet_rows = spark.read.parquet(parquet_path.as_posix()).count()
    parquet_bytes = sum(item.stat().st_size for item in parquet_path.glob('*.parquet'))
    print('Spark wrote the Parquet folder.')
except Exception as error:
    # On Windows without winutils.exe, Spark cannot set file permissions, so pandas writes the same rows.
    print('Spark could not write Parquet here:', type(error).__name__, '- trying pandas instead.')
    parquet_path = (era_output / 'era_rows_pandas.parquet').resolve()
    try:
        era_rows.toPandas().to_parquet(parquet_path, index=False)
        parquet_rows = len(pd.read_parquet(parquet_path))
        parquet_bytes = parquet_path.stat().st_size
    except Exception as pandas_error:
        print('pandas could not write Parquet either:', type(pandas_error).__name__, str(pandas_error)[:120])
        print('Install pyarrow in this kernel and restart it to run this check. The rest of the notebook does not need it.')
        parquet_rows, parquet_bytes = None, None
if parquet_rows is not None:
    assert parquet_rows == csv_rows
print('Parquet rows:', parquet_rows, '| CSV-scored rows:', csv_rows, '| bytes:', parquet_bytes)


# In[ ]:


from sklearn.datasets import dump_svmlight_file

libsvm_sample = fit_data.limit(2000).toPandas()
x_sample = np.array(libsvm_sample.features.apply(lambda vector: vector.toArray()).tolist())
libsvm_path = (era_output / 'fit_sample.libsvm').resolve()
dump_svmlight_file(x_sample, libsvm_sample.label.to_numpy(), libsvm_path.as_posix(), zero_based=False)
libsvm_check = spark.read.format('libsvm').load(libsvm_path.as_posix())
print('LIBSVM rows:', libsvm_check.count(), '| features per row:', x_sample.shape[1], '| bytes:', libsvm_path.stat().st_size)


# ## Chapter 5: Classification and regression
# 
# Compare Decision Tree, Random Forest, Gradient-Boosted Trees, logistic regression, linear SVM and a small neural network. A tree splits visits by feature values. A forest averages independently trained trees. Boosting adds trees in sequence to reduce the model loss. Choose model settings with validation average precision and choose a classification threshold on validation data. Later cells demonstrate three additional classifiers and forecast monthly inspection volume.

# ### Tune classifiers on the validation set
# 
# Fit the logistic regression penalty grid and the other classifiers on the training data. Use validation average precision to select settings, then choose each decision threshold by validation F1. The SVM uses a margin score.

# In[ ]:


def prediction_arrays(model, data, margin=False):
    score_column = 'rawPrediction' if margin else 'probability'
    samples = model.transform(data).select('label', score_column).collect()
    labels = np.fromiter((row[0] for row in samples), dtype=int, count=len(samples))
    scores = np.fromiter((row[1][1] for row in samples), dtype=float, count=len(samples))
    return labels, scores


def f1_cutoff(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros(len(thresholds)),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    i = np.argmax(f1)
    return float(thresholds[i]), float(f1[i])


candidates = {
    'Logistic Regression': [
        (
            f'L2={reg:g}',
            LogisticRegression(
                featuresCol='scaled_features', maxIter=40, regParam=reg, elasticNetParam=0.0
            ),
        )
        for reg in (0.0, 0.01, 0.1, 1.0)
    ],
    'Decision Tree': [
        (f'depth={depth}', DecisionTreeClassifier(maxDepth=depth, seed=SEED)) for depth in (5, 10)
    ],
    'Random Forest': [('50 trees, depth=8', RandomForestClassifier(numTrees=50, maxDepth=8, seed=SEED))],
    'GBT': [('20 iterations, depth=5', GBTClassifier(maxIter=20, maxDepth=5, seed=SEED))],
}
if RUN_EXTRA_CLASSIFIERS:
    input_size = int(fit_data.schema['scaled_features'].metadata['ml_attr']['num_attrs'])
    candidates['Linear SVM'] = [
        ('L2=0.1', LinearSVC(featuresCol='scaled_features', maxIter=25, regParam=0.1))
    ]
    candidates['Neural Network'] = [
        (
            '8 hidden units',
            MultilayerPerceptronClassifier(
                featuresCol='scaled_features', layers=[input_size, 8, 2], maxIter=30, seed=SEED
            ),
        )
    ]

selection, fitted = [], {}
for name, settings in candidates.items():
    for setting, estimator in settings:
        model = estimator.fit(fit_data)
        margin = name == 'Linear SVM'
        y_val, score_val = prediction_arrays(model, validation_data, margin)
        ap = average_precision_score(y_val, score_val)
        threshold, f1 = f1_cutoff(y_val, score_val)
        selection.append(
            {
                'model': name,
                'setting': setting,
                'validation_ap': ap,
                'validation_auc': roc_auc_score(y_val, score_val),
                'threshold': threshold,
                'validation_f1': f1,
            }
        )
        if name not in fitted or ap > fitted[name]['validation_ap']:
            fitted[name] = {**selection[-1], 'model_object': model, 'margin': margin}
    print('Finished:', name, '| selected:', fitted[name]['setting'])
tuning = pd.DataFrame(selection)
tuning.to_csv(era_output / 'model_validation.csv', index=False)
display(tuning.round(4))


# ### Evaluate on the held-out inspections
# 
# Apply the frozen settings and thresholds to the test data. Read the ROC and precision–recall curves alongside the test failure share and the counts of true and false alerts.

# In[ ]:


winner = max(fitted, key=lambda name: fitted[name]["validation_ap"])
model_rows, test_curves = [], {}
for name, choice in fitted.items():
    labels, scores = prediction_arrays(
        choice["model_object"], test_data, choice["margin"]
    )
    predictions = (scores >= choice["threshold"]).astype(int)
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    test_curves[name] = (labels, scores)
    model_rows.append(
        {
            "model": name,
            "setting": choice["setting"],
            "validation_ap": choice["validation_ap"],
            "threshold": choice["threshold"],
            "test_n": len(labels),
            "test_base_rate": labels.mean(),
            "test_auc": roc_auc_score(labels, scores),
            "test_ap": average_precision_score(labels, scores),
            "test_precision": precision_score(
                labels, predictions, zero_division=0
            ),
            "test_recall": recall_score(
                labels, predictions, zero_division=0
            ),
            "test_f1": f1_score(labels, predictions, zero_division=0),
            "tn": cm[0, 0],
            "fp": cm[0, 1],
            "fn": cm[1, 0],
            "tp": cm[1, 1],
        }
    )
model_results = pd.DataFrame(model_rows).sort_values(
    "validation_ap", ascending=False
)
model_results.to_csv(era_output / "model_test.csv", index=False)
print("Model selected by validation average precision:", winner)
display(model_results.round(4))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for name, (labels, scores) in test_curves.items():
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    axes[0].plot(fpr, tpr, label=name, lw=2 if name == winner else 1.25)
    axes[1].plot(
        recall, precision, label=name, lw=2 if name == winner else 1.25
    )
axes[0].plot([0, 1], [0, 1], ":", color="grey")
axes[1].axhline(
    model_results.iloc[0].test_base_rate, linestyle=":", color="grey"
)
axes[0].set(
    xlabel="False positive rate",
    ylabel="True positive rate",
    title="Test ROC curves",
)
axes[1].set(
    xlabel="Recall",
    ylabel="Precision",
    title="Test precision–recall curves",
)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle(DISPLAY_ERA)
fig.savefig(
    era_output / "model_roc_precision_recall.png",
    dpi=160,
    bbox_inches="tight",
)
plt.show()


# ### Save the fitted models and verify portable GBT scoring
# 
# Export fitted Spark pipelines when the local Hadoop filesystem supports model writes. The portable JSON stores the fitted Spark GBT trees and encoder for cross-policy scoring on either platform. It is checked against live Spark predictions. Saved held-out feature counts omit inspection and licence identifiers.

# In[ ]:


from scipy.special import expit
from pyspark.ml import PipelineModel

base_features = categories + ['month', 'log_prior_count', 'prior_rate']
gbt = fitted['GBT']['model_object']

def export_node(node):
    if node.getClass().getSimpleName() == 'LeafNode':
        return {'value': float(node.prediction())}
    split = node.split()
    rule = {'column': int(split.featureIndex()),
            'left': export_node(node.leftChild()), 'right': export_node(node.rightChild())}
    if split.getClass().getSimpleName() == 'ContinuousSplit':
        rule['threshold'] = float(split.threshold())
    else:
        rule['left_categories'] = [float(x) for x in split.leftCategories()]
    return rule

# Ask the fitted Spark encoder how it represents every known category and an unseen category.
probe = []
for index, feature in enumerate(categories):
    labels_for_feature = preprocess.stages[index].labels
    for label in [*labels_for_feature, None]:
        values = [None]*len(categories)
        values[index] = label
        probe.append((index, label, *values, 0., 0., 0.))
probe_schema = ('probe_group int, probe_label string, facility string, risk string, '
                'inspection_type string, month double, log_prior_count double, prior_rate double')
probe_results = preprocess.transform(spark.createDataFrame(probe, schema=probe_schema))
encoder = [{'name': feature, 'codes':{}, 'unknown':-1, 'size':0} for feature in categories]
for row in probe_results.select('probe_group','probe_label',*encoded).collect():
    group = encoder[row.probe_group]
    vector = row[encoded[row.probe_group]].toArray()
    active = np.flatnonzero(vector)
    assert len(active) <= 1 and (not len(active) or vector[active[0]] == 1)
    code = int(active[0]) if len(active) else -1
    group['size'] = len(vector)
    if row.probe_label is None:
        group['unknown'] = code
    else:
        group['codes'][row.probe_label] = code

gbt_bundle = {
    'format':1, 'era':ERA, 'policy_cutoff':CHANGE, 'test_start':TEST_START,
    'source_csv':period_csv_file.name, 'learner':'Spark GBT', 'features':base_features,
    'encoding':encoder, 'tree_weights':[float(w) for w in gbt.treeWeights],
    'trees':[export_node(tree._java_obj.rootNode()) for tree in gbt.trees],
    'threshold':float(fitted['GBT']['threshold']),
}

def tree_features(profile, bundle):
    groups = bundle['encoding']
    design = np.zeros((len(profile),sum(g['size'] for g in groups)+3))
    start_col = 0
    for group in groups:
        ids = profile[group['name']].map(group['codes']).fillna(group['unknown']).to_numpy(dtype=int)
        present = ids >= 0
        design[np.flatnonzero(present), start_col+ids[present]] = 1.
        start_col += group['size']
    design[:,start_col:] = profile[bundle['features'][-3:]].to_numpy(dtype=float)
    return design

def score_gbt(profile, bundle):
    matrix = tree_features(profile, bundle)
    margin = np.zeros(len(profile))

    def fill(node, indices, weight):
        if len(indices)==0:
            return
        if 'value' in node:
            margin[indices] += weight*node['value']
            return
        values = matrix[indices,node['column']]
        left = values <= node['threshold'] if 'threshold' in node else np.isin(values,node['left_categories'])
        fill(node['left'],indices[left],weight)
        fill(node['right'],indices[~left],weight)

    all_indices = np.arange(len(profile))
    for tree, weight in zip(bundle['trees'],bundle['tree_weights']):
        fill(tree,all_indices,weight)
    return expit(2*margin)

# Check the portable scorer against fitted Spark predictions before saving it.
reference_probe = (gbt.transform(preprocess.transform(test.limit(500)))
                   .select(*base_features,'probability').collect())
probe_profiles = pd.DataFrame([{k:row[k] for k in base_features} for row in reference_probe])
spark_scores = np.array([row.probability[1] for row in reference_probe])
assert np.allclose(score_gbt(probe_profiles,gbt_bundle),spark_scores,atol=1e-12,rtol=1e-9)
(era_output/'spark_gbt_portable.json').write_text(json.dumps(gbt_bundle,allow_nan=False,indent=2),encoding='utf-8')

held_profiles = (test.groupBy(*base_features).agg(F.count('*').alias('inspections'),
                  F.sum(F.col('label').cast('int')).alias('failures')).toPandas())
assert held_profiles.inspections.sum()==split_sizes[-1]
held_profiles.to_csv(era_output/'heldout_feature_counts.csv',index=False)

hadoop = os.environ.get('HADOOP_HOME')
local_writes_supported = os.name!='nt' or bool(hadoop and (Path(hadoop)/'bin/winutils.exe').is_file())
save_native = local_writes_supported if SAVE_NATIVE_SPARK_MODELS is None else SAVE_NATIVE_SPARK_MODELS
if save_native:
    native_model_root = era_output/'spark_models'
    native_model_root.mkdir(exist_ok=True)
    for name, choice in fitted.items():
        path = native_model_root/re.sub(r'[^a-z0-9]+','_',name.lower()).strip('_')
        pipeline = PipelineModel(stages=[*preprocess.stages,choice['model_object']])
        pipeline.write().overwrite().save(path.resolve().as_posix())
    print('Saved native Spark pipelines under',native_model_root)
else:
    print('Native Spark pipeline exports are disabled here. The exact portable Spark GBT is saved as JSON.')
print(f'Portable scorer matched {len(spark_scores)} Spark predictions. Exported held-out feature counts without identifiers.')


# ### Check calibration, uncertainty and feature importance
# 
# Measure calibration of the validation-selected probability model on held-out visits. Bootstrap the winner’s ROC AUC and average precision at visit level. Repeated visits can make those intervals too narrow. For GBT, compare grouped split importance with the change in average precision when one original feature is shuffled.

# In[ ]:


from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

calibration_name = (winner if not fitted[winner]['margin']
                    else max((k for k in fitted if not fitted[k]['margin']),key=lambda k:fitted[k]['validation_ap']))
cal_y, cal_score = test_curves[calibration_name]
fraction_positive, mean_probability = calibration_curve(cal_y,cal_score,n_bins=10,strategy='quantile')
brier = brier_score_loss(cal_y,cal_score)
pd.DataFrame({'mean_probability':mean_probability,'observed_failure_share':fraction_positive}).to_csv(
    era_output/'calibration_bins.csv',index=False)

win_y, win_score = test_curves[winner]
bootstrap_rng = np.random.default_rng(SEED)
bootstrap_metrics = []
for _ in range(300):
    draw = bootstrap_rng.integers(0,len(win_y),len(win_y))
    labels, predictions = win_y[draw], win_score[draw]
    if np.unique(labels).size == 2:
        bootstrap_metrics.append([roc_auc_score(labels,predictions),
                                  average_precision_score(labels,predictions)])
intervals = pd.DataFrame([{'model':winner, 'metric':metric,'estimate':estimate,
                           'lower_95':low,'upper_95':high,'resamples':len(bootstrap_metrics)}
                          for metric, estimate, (low,high) in zip(
    ['ROC AUC','Average precision'],
    [roc_auc_score(win_y,win_score),average_precision_score(win_y,win_score)],
    np.percentile(bootstrap_metrics,[2.5,97.5],axis=0).T)])
intervals.to_csv(era_output/'test_bootstrap_intervals.csv',index=False)
display(intervals.round(4))

names = list(base_features)
weights = gbt.featureImportances.toArray()
importance = {}
start_col = 0
for group in gbt_bundle['encoding']:
    importance[group['name']] = weights[start_col:start_col+group['size']].sum()
    start_col += group['size']
importance.update({name:float(weights[start_col+i]) for i,name in enumerate(names[-3:])})

# Use a fixed test sample for grouped permutation. Shuffle the original categories together
# within each feature so the encoded categories remain valid.
test_sample = (test.select(*base_features,'label').sample(False,min(1.,10000/split_sizes[-1]),seed=SEED)
               .limit(12000).toPandas())
target = test_sample.label.to_numpy()
initial_ap = average_precision_score(target,score_gbt(test_sample,gbt_bundle))
rng_importance = np.random.default_rng(SEED)
permutation = []
for feature in names:
    drops = []
    for _ in range(5):
        shuffled = test_sample.copy()
        shuffled[feature] = rng_importance.permutation(test_sample[feature].to_numpy())
        drops.append(initial_ap-average_precision_score(target,score_gbt(shuffled,gbt_bundle)))
    permutation.append({'feature':feature,'split_importance':float(importance[feature]),
                        'mean_ap_drop':float(np.mean(drops)),'sd_ap_drop':float(np.std(drops)),
                        'test_sample_n':len(test_sample)})
feature_table = pd.DataFrame(permutation).sort_values('mean_ap_drop')
feature_table.to_csv(era_output/'gbt_feature_importance.csv',index=False)
display(feature_table.round(4))

fig,axes = plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
axes[0].plot([0,1],[0,1],':',color='grey')
axes[0].plot(mean_probability,fraction_positive,marker='o')
axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Binned predicted probability',ylabel='Observed failure share',
            title=f'{calibration_name} calibration\nBrier score {brier:.3f}')
axes[1].barh(feature_table.feature,feature_table.split_importance,color='#386E89')
axes[1].set(title='GBT split importance',xlabel='Share of split importance')
axes[2].barh(feature_table.feature,feature_table.mean_ap_drop,xerr=feature_table.sd_ap_drop,color='#AC673D')
axes[2].axvline(0,color='grey',linewidth=.8)
axes[2].set(title='GBT permutation importance',xlabel='Decrease in test AP')
fig.suptitle(DISPLAY_ERA)
fig.savefig(era_output/'model_calibration_and_importance.png',dpi=160,bbox_inches='tight')
plt.show()


# ### Bootstrap intervals for every classifier
# 
# The earlier interval covered only the winning model. This cell repeats the same resampling for all six classifiers on the test period, so the models can be compared with each other. Each interval comes from 300 resamples of the test visits.

# In[ ]:


all_intervals = []
boot_rng = np.random.default_rng(SEED)
for name, (y_true, y_score) in test_curves.items():
    draws = []
    for _ in range(300):
        draw = boot_rng.integers(0, len(y_true), len(y_true))
        labels_b = y_true[draw]
        if np.unique(labels_b).size == 2:
            draws.append([roc_auc_score(labels_b, y_score[draw]), average_precision_score(labels_b, y_score[draw])])
    draws = np.array(draws)
    estimates = [roc_auc_score(y_true, y_score), average_precision_score(y_true, y_score)]
    for metric, estimate, (low, high) in zip(['ROC AUC', 'Average precision'], estimates, np.percentile(draws, [2.5, 97.5], axis=0).T):
        all_intervals.append(dict(model=name, metric=metric, estimate=estimate, lower_95=low, upper_95=high, resamples=len(draws)))
all_intervals = pd.DataFrame(all_intervals)
all_intervals.to_csv(era_output / 'test_bootstrap_intervals_all.csv', index=False)
display(all_intervals.round(4))


# ### Break down failures, conditional passes and repeat outcomes
# 
# Use scored visit counts behind every rate. The previous-day comparison uses the nearest earlier scored day in the same era. Grouping by day avoids arbitrary ordering of simultaneous visits. Violation items are counted once per inspection and individual codes can have different meanings across the policy eras.

# In[ ]:


def grouped_outcomes(frame, key):
    reduced = (frame.groupBy(key).agg(F.count('*').alias('inspections'),
               F.sum('failed').alias('failures'),
               F.sum((F.col('outcome')=='Pass w/ Conditions').cast('int')).alias('conditional_passes')))
    table = reduced.toPandas().rename(columns={key:'group'})
    table['failure_rate'] = table.failures/table.inspections
    table['conditional_rate'] = table.conditional_passes/table.inspections
    return table.sort_values('inspections',ascending=False)

detail = {key:grouped_outcomes(scored,key) for key in ('risk','inspection_type','month','facility')}
for key,table in detail.items():
    assert table.inspections.sum()==number_of_scored_inspections and table.failures.sum()==number_of_failed_inspections

prior_visits = Window.partitionBy('licence').orderBy('date')
previous_day = (daily.withColumn('previous_failed',F.lag('daily_failed').over(prior_visits))
                .select('licence','date','previous_failed'))
previous_records = (scored.select('licence','date','failed','outcome').join(previous_day,['licence','date'],'left')
                    .withColumn('previous_status', F.when(F.col('licence').isNull() | (F.col('licence')<=0), 'Missing or placeholder licence')
                     .when(F.col('previous_failed').isNull(),'No earlier scored day in this era')
                     .when(F.col('previous_failed')>0,'Previous scored day had a failure')
                     .otherwise('Previous scored day had no failures')))
detail['previous_status'] = grouped_outcomes(previous_records,'previous_status')
for key,frame in detail.items():
    frame.to_csv(era_output/f'breakdown_{key}.csv',index=False)

for key in ('risk','inspection_type','previous_status'):
    print(key.replace('_',' ').capitalize())
    display(detail[key].head(8).round(4))

annual_counts = np.column_stack([yearly.failures,yearly.inspections-yearly.failures])
chi2,pvalue,dof,_ = chi2_contingency(annual_counts)
print(f'Failure by year: chi-square = {chi2:.1f}, df = {dof}, p = {pvalue:.3g}. Repeat visits limit the independence assumption.')

reported = scored.filter(F.col('violations').isNotNull() & (F.length(F.trim('violations'))>0))
outcome_citations = (reported.select('inspection_id','outcome',F.explode(F.split('violations','[|]')).alias('citation'))
                     .withColumn('code',F.regexp_extract('citation',r'^\s*([0-9]+)[.]',1))
                     .withColumn('title',F.regexp_extract('citation',r'^\s*[0-9]+[.]\s*(.*?)(?:\s*[-]\s*Comments|$)',1))
                     .filter(F.col('code')!=''))
citation_per_visit = (outcome_citations.groupBy('inspection_id','outcome')
                      .agg(F.countDistinct('code').alias('cited_items')))
codes_by_outcome = (citation_per_visit.groupBy('outcome').agg(F.count('*').alias('visits_with_parsed_codes'),
                     F.avg('cited_items').alias('mean_distinct_items')).toPandas())
frequent_citations = (outcome_citations.filter(F.col('outcome')=='Fail').groupBy('code')
                      .agg(F.countDistinct('inspection_id').alias('failed_visits'),
                           F.max('title').alias('description')).orderBy(F.desc('failed_visits'),'code').toPandas())
frequent_citations['share_of_all_failed_visits'] = frequent_citations.failed_visits/number_of_failed_inspections
codes_by_outcome.to_csv(era_output/'violations_per_visit.csv',index=False)
frequent_citations.to_csv(era_output/'common_failed_violation_items.csv',index=False)
display(codes_by_outcome.round(3))
display(frequent_citations.head(10).round(4))

fig,axes = plt.subplots(1,3,figsize=(14,4),sharex=True,layout='constrained')
for ax,key,title in zip(axes,('risk','inspection_type','previous_status'),
                        ('Recorded risk','Inspection type','Earlier scored outcome')):
    measures = detail[key].head(7).iloc[::-1]
    ax.barh(measures.group,100*measures.failure_rate,color='#407690')
    ax.set(xlabel='Failure rate (%)',title=title)
    ax.tick_params(axis='y',labelsize=8)
fig.suptitle(DISPLAY_ERA)
fig.savefig(era_output/'risk_type_and_repeat_failures.png',dpi=160,bbox_inches='tight')
plt.show()


# ### Try kernel SVM and two introductory classifiers
# 
# A distance-weighted vote among 25 nearby training visits gives the KNN failure score. The RBF SVM and Gaussian Naive Bayes use the same sampled visits and chronological splits. Their head-to-head comparison uses this sample’s failure share as a reference. The main Spark leaderboard uses the full test set.

# In[ ]:


from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Use a deterministic bounded sample so the kernel methods fit on a laptop.
def classification_sample(block, per_class):
    return (block.select('label','scaled_features').sampleBy(
        'label', {0.0:per_class, 1.0:per_class}, seed=SEED).collect())

sampled = [classification_sample(block, fraction) for block,fraction in
           zip((fit_data, validation_data, test_data), (.045,.20,.17))]
samples = [(np.stack([r.scaled_features.toArray() for r in part]),
            np.asarray([r.label for r in part], dtype=int)) for part in sampled]
(x_train,y_train),(x_val,y_val),(x_test,y_test) = samples
example_models = {
    'RBF kernel SVM': SVC(C=1.0, gamma='scale'),
    'K-nearest neighbours': KNeighborsClassifier(n_neighbors=25, weights='distance'),
    'Gaussian Naive Bayes': GaussianNB(),
}
sample_results = []
for name, estimator in example_models.items():
    estimator.fit(x_train, y_train)
    score = (lambda x: estimator.decision_function(x)) if name == 'RBF kernel SVM' else (
             lambda x: estimator.predict_proba(x)[:,1])
    threshold, _ = f1_cutoff(y_val, score(x_val))
    evidence = score(x_test)
    sample_results.append({'model':name,'train_n':len(y_train),'validation_n':len(y_val),
                           'test_n':len(y_test),'test_base_rate':y_test.mean(),'threshold':threshold,
                           'test_auc':roc_auc_score(y_test,evidence),
                           'test_ap':average_precision_score(y_test,evidence),
                           'test_f1':f1_score(y_test,evidence>=threshold,zero_division=0)})
optional_classification = pd.DataFrame(sample_results)
optional_classification.to_csv(era_output/'classifier_examples.csv',index=False)
display(optional_classification.round(4))


# ### What gradient descent learns from inspection history
# 
# This small logistic model uses month, earlier visit count and earlier failure share from the training period. Each update subtracts the mean gradient of the logistic loss. Scaling and the learning rate use only the training sample. The curve shows optimization on those visits.

# In[ ]:


from scipy.special import expit
from sklearn.preprocessing import StandardScaler as NumericScaler

numeric = ['month','log_prior_count','prior_rate']
gd_rows = training.select(*numeric,'label').sample(False,0.05,seed=SEED).toPandas()
design = NumericScaler().fit_transform(gd_rows[numeric])
design = np.column_stack([np.ones(len(design)),design])
target_gd = gd_rows.label.to_numpy()
weights_gd = np.zeros(design.shape[1])
step_size = 1 / (np.linalg.norm(design,2)**2 / (4*len(design)))
losses = []
for iteration in range(61):
    logits = design @ weights_gd
    losses.append(np.mean(np.logaddexp(0,logits)-target_gd*logits))
    if iteration < 60:
        weights_gd -= step_size * (design.T @ (expit(logits)-target_gd)) / len(design)
assert losses[-1] <= losses[0]
pd.DataFrame({'iteration':range(len(losses)),'training_loss':losses}).to_csv(era_output/'gradient_descent.csv',index=False)
fig, ax = plt.subplots(figsize=(6,3.4),layout='constrained')
ax.plot(losses)
ax.set(xlabel='Gradient updates',ylabel='Mean logistic loss',title=f'{DISPLAY_ERA} · Training loss')
fig.savefig(era_output/'gradient_descent.png',dpi=150)
plt.show()


# ### How much do classifier scores change across time?
# 
# All three periods use the model chosen on validation average precision. Read the gaps alongside the failure share in each split because average precision also changes with the frequency of failures.

# In[ ]:


split_metrics=[]
for name, choice in fitted.items():
    tr_y,tr_score=prediction_arrays(choice['model_object'],fit_data,choice['margin'])
    te_y,te_score=test_curves[name]
    split_metrics.append(dict(model=name,train_ap=average_precision_score(tr_y,tr_score),validation_ap=choice['validation_ap'],test_ap=average_precision_score(te_y,te_score),train_auc=roc_auc_score(tr_y,tr_score),validation_auc=choice['validation_auc'],test_auc=roc_auc_score(te_y,te_score),train_share=tr_y.mean(),validation_share=validation_data.agg(F.avg('label')).first()[0],test_share=te_y.mean()))
split_metrics=pd.DataFrame(split_metrics)
split_metrics['train_minus_test_ap']=split_metrics.train_ap-split_metrics.test_ap
split_metrics.to_csv(era_output/'classifier_split_metrics.csv',index=False)
display(split_metrics.round(3))


# ### L1 and L2 penalties for logistic regression
# 
# L1 can set coefficients to zero. L2 shrinks them smoothly. Both use the same training data and four penalty strengths. At zero they share the unpenalized fit. Only the validation winner within each family is scored on the test period. L1 adds a penalty proportional to the sum of absolute coefficients. L2 uses their squared lengths.

# In[ ]:


penalty_rows=tuning.loc[tuning.model.eq('Logistic Regression'),['setting','validation_ap','validation_auc']].to_dict('records')
l1_models={}
for strength in (0.0,0.01,0.1,1.0):
    setting=f'L1={strength:g}'
    if strength==0:
        penalty_rows.append({**next(row for row in penalty_rows if row['setting']=='L2=0'),'setting':setting})
        continue
    estimator=LogisticRegression(featuresCol='scaled_features',maxIter=40,regParam=strength,elasticNetParam=1)
    model=estimator.fit(fit_data)
    l1_models[setting]=model
    labels,scores=prediction_arrays(model,validation_data)
    penalty_rows.append(dict(setting=setting,validation_ap=average_precision_score(labels,scores),validation_auc=roc_auc_score(labels,scores)))
penalties=pd.DataFrame(penalty_rows)
penalties['family']=penalties.setting.str[:2]
for family, group in penalties.groupby('family'):
    idx=group.validation_ap.idxmax()
    setting=penalties.loc[idx,'setting']
    if family=='L2':
        selected=fitted['Logistic Regression']['model_object']
    elif setting=='L1=0':
        selected=candidates['Logistic Regression'][0][1].fit(fit_data) if fitted['Logistic Regression']['setting']!='L2=0' else fitted['Logistic Regression']['model_object']
    else:
        selected=l1_models[setting]
    labels,scores=prediction_arrays(selected,test_data)
    penalties.loc[idx,['selected_test_ap','selected_test_auc']]=[average_precision_score(labels,scores),roc_auc_score(labels,scores)]
penalties.to_csv(era_output/'logistic_penalties.csv',index=False)
display(penalties.round(3))


# ### Why the strongest L1 penalties predict one value
# 
# At large penalties L1 pushes every coefficient to exactly zero. Then every visit gets the same score, so the ROC AUC is 0.5. The grid below starts smaller and counts the non-zero coefficients at each strength. A constant score row is flagged in the table. This shows where L1 starts to select features and where it stops.

# In[ ]:


sparsity_rows = []
for strength in (0.0001, 0.001, 0.01, 0.1, 1.0):
    l1_model = LogisticRegression(featuresCol='scaled_features', maxIter=40, regParam=strength, elasticNetParam=1).fit(fit_data)
    weights = l1_model.coefficients.toArray()
    labels, scores = prediction_arrays(l1_model, validation_data)
    sparsity_rows.append(dict(
        regParam=strength,
        nonzero_coefficients=int(np.count_nonzero(weights)),
        total_coefficients=weights.size,
        validation_ap=average_precision_score(labels, scores),
        validation_auc=roc_auc_score(labels, scores),
        constant_score=bool(np.unique(scores).size == 1),
    ))
l1_sparsity = pd.DataFrame(sparsity_rows)
l1_sparsity.to_csv(era_output / 'logistic_l1_sparsity.csv', index=False)
display(l1_sparsity.round(4))


# ### Logistic regression coefficients
# 
# The table uses the L2 model chosen on validation average precision. The inputs are standardised, so each coefficient is the change in log-odds of failure for a one standard deviation change. The odds ratio is the exponent of the coefficient. The names come from the feature metadata that Spark stores with the assembled vector, so each name sits next to its own coefficient.

# In[ ]:


# Read each slot name from the assembled feature metadata, so the names match the coefficients.
attribute_groups = fit_data.schema['features'].metadata['ml_attr']['attrs']
slot_names = {attribute['idx']: attribute['name'] for group in attribute_groups.values() for attribute in group}
coef_names = [slot_names[index] for index in range(len(slot_names))]
l2_weights = fitted['Logistic Regression']['model_object'].coefficients.toArray()
assert len(coef_names) == l2_weights.size, (len(coef_names), l2_weights.size)
logit_coefficients = pd.DataFrame({'feature': coef_names, 'coefficient': l2_weights})
logit_coefficients['odds_ratio'] = np.exp(logit_coefficients.coefficient)
logit_coefficients = logit_coefficients.sort_values('coefficient', key=np.abs, ascending=False)
logit_coefficients.to_csv(era_output / 'logistic_coefficients.csv', index=False)
display(logit_coefficients.head(15).round(4))


# ### K-nearest neighbours on the shared test sample
# 
# The three classifiers saw the same sampled inspections. The dashed line is the failure share on the test sample, the reference for average precision. A higher value means failed visits ranked nearer the top.

# In[ ]:


# K-nearest neighbours on the shared test sample.
fig, ax = plt.subplots(figsize=(7, 3), layout='constrained')
ax.scatter(
    optional_classification.test_ap, optional_classification.model, s=65
)
ax.axvline(
    y_test.mean(), ls='--', color='grey', label='Sample failure share'
)
ax.set(xlabel='Test average precision', title=DISPLAY_ERA, xlim=(0, 1))
ax.legend()
fig.savefig(era_output / 'knn_sample_comparison.png', dpi=160)
plt.show()


# ### Which inspections did the tree models miss?
# 
# Rows show the observed outcome and columns show the prediction at the validation-selected threshold. The lower-left cell counts failed visits the model missed. The upper-right cell counts false alarms.

# In[ ]:


fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='constrained')
for ax, name in zip(axes, ['Decision Tree', 'Random Forest', 'GBT']):
    row = model_results.set_index('model').loc[name]
    matrix = (
        row[['tn', 'fp', 'fn', 'tp']].to_numpy(dtype=int).reshape(2, 2)
    )
    ax.imshow(
        matrix, cmap='Blues', vmin=0, vmax=len(test_curves[name][0])
    )
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(
            c,
            r,
            f'{value:,}',
            ha='center',
            va='center',
            color=(
                'white'
                if value > len(test_curves[name][0]) * 0.55
                else 'black'
            ),
        )
    ax.set(
        title=name,
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=['Other', 'Fail'],
        yticklabels=['Other', 'Fail'],
        xlabel='Predicted',
    )
axes[0].set_ylabel('Observed')
fig.suptitle(DISPLAY_ERA)
fig.savefig(era_output / 'tree_confusion_matrices.png', dpi=160)
plt.show()


# ## Chapter 6: Clustering facility types
# 
# Do facility types with similar failure rates also have similar conditional-pass rates and inspection volumes? Each point is one facility type with at least 100 scored visits. Volume enters on a log scale so a handful of large categories do not dominate distances. We compare K-means with two graph-based methods and check how assignments change with the scaling.

# ### Fit K-means and project the same facility types with PCA
# 
# The elbow curve and silhouette scores show how the grouping changes with k. We keep four groups for the cross-period description where the data support four. Agreement between seeds measures stability. The PCA axis labels give the fraction of variation visible in each direction.

# Spark sets the starting centres with `initMode`. The default is k-means||, which is the parallel form of k-means++. It picks new starting centres with probability in proportion to their distance from the centres already chosen. Each pass reads the data once, so it works on large data. The result is a better start than random centres, and the elbow curve above uses the same setting.

# In[ ]:


from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import PCA
from sklearn.metrics import adjusted_rand_score

kind = (
    scored.groupBy('facility')
    .agg(
        F.count('*').alias('inspections'),
        F.avg('failed').alias('failure_rate'),
        F.avg((F.col('outcome') == 'Pass w/ Conditions').cast('int')).alias(
            'conditional_rate'
        ),
    )
    .filter(F.col('inspections') >= 100)
    .withColumn('log_volume', F.log10('inspections'))
)
assembled = VectorAssembler(
    inputCols=['failure_rate', 'conditional_rate', 'log_volume'],
    outputCol='profile',
).transform(kind)
scaled = (
    StandardScaler(
        inputCol='profile', outputCol='scaled', withMean=True, withStd=True
    )
    .fit(assembled)
    .transform(assembled)
    .cache()
)
profile_count = scaled.count()
if profile_count < 4:
    raise ValueError(
        'Clustering needs at least four facility types with 100 scored visits.'
    )
profile_vectors = np.stack(
    [
        row.scaled.toArray()
        for row in scaled.orderBy('facility').select('scaled').collect()
    ]
)
cluster_runs, cluster_models = [], {}
for k in range(2, min(8, profile_count - 1) + 1):
    model = KMeans(
        k=k, seed=SEED, initMode='k-means||', featuresCol='scaled'
    ).fit(scaled)
    groups = np.array(
        [
            row.prediction
            for row in model.transform(scaled)
            .orderBy('facility')
            .select('prediction')
            .collect()
        ]
    )
    separation = (
        silhouette_score(profile_vectors, groups)
        if 1 < len(np.unique(groups)) < len(groups)
        else np.nan
    )
    cluster_runs.append(
        {
            'k': k,
            'wcss': model.summary.trainingCost,
            'silhouette': separation,
        }
    )
    cluster_models[k] = (model, groups)
cluster_search = pd.DataFrame(cluster_runs)
chosen_k = 4 if 4 in cluster_models else max(cluster_models)
cluster_model, assignment = cluster_models[chosen_k]
sensitivity = []
for seed in (7, 99):
    alternate = KMeans(k=chosen_k, seed=seed, featuresCol='scaled').fit(
        scaled
    )
    alt = [
        row.prediction
        for row in alternate.transform(scaled)
        .orderBy('facility')
        .select('prediction')
        .collect()
    ]
    sensitivity.append(
        {
            'seed': seed,
            'adjusted_rand_against_seed_42': adjusted_rand_score(
                assignment, alt
            ),
        }
    )
projection = PCA(k=2, inputCol='scaled', outputCol='coordinates').fit(
    scaled
)
coordinates = (
    projection.transform(cluster_model.transform(scaled))
    .orderBy('facility')
    .collect()
)
cluster_profiles = pd.DataFrame(
    [
        {
            'facility': r.facility,
            'inspections': r.inspections,
            'failure_rate': r.failure_rate,
            'conditional_rate': r.conditional_rate,
            'cluster': r.prediction,
            'pc1': r.coordinates[0],
            'pc2': r.coordinates[1],
        }
        for r in coordinates
    ]
)
explained = [float(value) for value in projection.explainedVariance]
cluster_profiles.to_csv(era_output / 'cluster_profiles.csv', index=False)
display(cluster_search.round(4))
display(pd.DataFrame(sensitivity).round(4))
print(
    f'Four-cluster reference where supported: k={chosen_k}. PCA variance: {explained[0]:.1%} + {explained[1]:.1%}.'
)
display(
    cluster_profiles.groupby('cluster')
    .agg(
        types=('facility', 'size'),
        inspections=('inspections', 'sum'),
        mean_failure_rate=('failure_rate', 'mean'),
    )
    .round(4)
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
axes[0].plot(cluster_search.k, cluster_search.wcss, marker='o')
axes[0].axvline(chosen_k, ls='--', color='grey', lw=1)
axes[0].set(
    xlabel='Clusters (k)',
    ylabel='Within-cluster sum of squares',
    title='Elbow curve',
)
for label, group in cluster_profiles.groupby('cluster'):
    axes[1].scatter(group.pc1, group.pc2, label=f'Cluster {label}')
for row in cluster_profiles.nlargest(4, 'inspections').itertuples():
    axes[1].annotate(
        row.facility.title(),
        (row.pc1, row.pc2),
        xytext=(4, 4),
        textcoords='offset points',
        fontsize=7,
    )
axes[1].set(
    xlabel=f'PC1 ({explained[0]:.0%})',
    ylabel=f'PC2 ({explained[1]:.0%})',
    title='PCA view of facility profiles',
)
axes[1].legend(fontsize=8)
fig.suptitle(DISPLAY_ERA)
fig.savefig(
    era_output / 'kmeans_elbow_pca.png', dpi=160, bbox_inches='tight'
)
plt.show()


# ### Bubble chart of facility inspection outcomes
# 
# Each bubble represents a facility type with at least 100 scored inspections. Its area is proportional to the number of scored inspections in this period. Color identifies the K-means cluster. Run this cell on its own to use the packaged results, or after clustering to plot the current run.

# In[ ]:


from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# A fresh kernel can draw this figure directly from the packaged cluster results.
if 'cluster_profiles' in globals():
    bubble_profiles = cluster_profiles
else:
    bubble_root = next(folder for folder in (Path.cwd(), *Path.cwd().parents)
                       if (folder / 'results' / 'after' / 'cluster_profiles.csv').is_file())
    bubble_profiles = pd.read_csv(bubble_root / 'results' / 'after' / 'cluster_profiles.csv')

fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
largest_count = bubble_profiles['inspections'].max()
for cluster_id, members in bubble_profiles.groupby('cluster'):
    ax.scatter(members['failure_rate'] * 100, members['conditional_rate'] * 100,
               s=1500 * members['inspections'] / largest_count,
               color=plt.get_cmap('tab10')(int(cluster_id) % 10), alpha=0.65,
               edgecolors='black', linewidths=0.5, label=str(cluster_id))
ax.set(title='Facility outcome profiles: From 1 July 2018',
       xlabel='Failed inspections (%)', ylabel='Pass with conditions (%)')
from matplotlib.lines import Line2D

cluster_keys = [Line2D([], [], marker='o', linestyle='none', markersize=8,
                       color=plt.get_cmap('tab10')(int(group) % 10), label=str(group))
                for group in sorted(bubble_profiles['cluster'].unique())]
cluster_legend = ax.legend(handles=cluster_keys, title='K-means cluster',
                           loc='upper left', bbox_to_anchor=(1.02, 1))
ax.add_artist(cluster_legend)
size_keys = [Line2D([], [], marker='o', linestyle='none', color='gray',
                    markersize=(1500 * count / largest_count) ** 0.5, label=f'{count:,}')
             for count in (1000, 10000, 50000) if count <= largest_count]
ax.legend(handles=size_keys, title='Number of inspections', loc='upper left',
          bbox_to_anchor=(1.02, 0.56), borderpad=1.8, labelspacing=2.2,
          handlelength=3.2, handletextpad=1.0)
ax.margins(x=0.12, y=0.15)
ax.grid(alpha=0.2)
ax.set_axisbelow(True)
if 'era_output' in globals():
    fig.savefig(era_output / 'fig5_bubble.png', dpi=200)
plt.show()


# ### Compare K-means with spectral clustering
# 
# Build a nearest-neighbour graph using the same scaled facility profiles. The adjusted Rand index compares assignments without relying on numerical cluster labels.

# In[ ]:


# The adjusted Rand index compares assignments without relying on numerical cluster
# labels.
from sklearn.cluster import SpectralClustering

spectral = SpectralClustering(n_clusters=chosen_k, affinity='nearest_neighbors',
                              n_neighbors=min(6,len(profile_vectors)-1), assign_labels='kmeans',
                              random_state=SEED).fit_predict(profile_vectors)
comparison_clusters = cluster_profiles.assign(spectral_cluster=spectral)
comparison_clusters.to_csv(era_output/'spectral_clusters.csv',index=False)
print(f'Adjusted Rand agreement vs. K-means: {adjusted_rand_score(assignment,spectral):.3f}.')
display(pd.crosstab(comparison_clusters.cluster,comparison_clusters.spectral_cluster,
                    rownames=['K-means'],colnames=['Spectral']))


# ### Do the clustering methods group the same facility types?
# 
# Each dot is a facility type. All three panels use the same two PCA coordinates. Matching colors identify the closest correspondence to K-means. Spectral clustering and power iteration use the same neighbour links, with self-links omitted from the Spark edge list. The adjusted Rand index compares assignments across all pairs of types.

# In[ ]:


from itertools import combinations
from scipy.optimize import linear_sum_assignment
from pyspark.ml.clustering import PowerIterationClustering
from sklearn.neighbors import kneighbors_graph

graph = kneighbors_graph(
    profile_vectors,
    n_neighbors=min(6, len(profile_vectors) - 1),
    include_self=True,
)
affinity = (graph + graph.T) * 0.5
edges = [
    (int(i), int(j), float(affinity[i, j]))
    for i, j in zip(*affinity.nonzero())
    if i < j
]
edge_values = ", ".join(
    f"({i}L, {j}L, {weight}D)" for i, j, weight in edges
)
edge_frame = spark.sql(
    f"SELECT * FROM VALUES {edge_values} AS graph(src, dst, weight)"
)
pic = PowerIterationClustering(
    k=chosen_k, maxIter=50, initMode="degree", weightCol="weight"
)
pic_rows = pic.assignClusters(edge_frame).orderBy("id").collect()
assert [r.id for r in pic_rows] == list(range(len(assignment)))
labels_by_method = {
    "K-means": assignment,
    "Spectral": spectral,
    "Power iteration": np.array([r.cluster for r in pic_rows]),
}


def match_labels(reference, other):
    table = pd.crosstab(reference, other)
    rows, cols = linear_sum_assignment(-table.to_numpy())
    mapping = dict(zip(table.columns[cols], table.index[rows]))
    return np.array([mapping.get(x, chosen_k + int(x)) for x in other])


group_table = cluster_profiles[["facility", "pc1", "pc2"]].copy()
fig, axes = plt.subplots(
    1, 3, figsize=(13, 4), sharex=True, sharey=True, layout="constrained"
)
for ax, (name, labels) in zip(axes, labels_by_method.items()):
    aligned = match_labels(assignment, labels)
    group_table[name] = labels
    group_table[name + " aligned"] = aligned
    for label in sorted(set(aligned)):
        members = group_table.loc[aligned == label]
        ax.scatter(
            members.pc1,
            members.pc2,
            label=f"{label}",
            color=plt.get_cmap("tab10")(int(label) % 10),
        )
    ax.set(title=name, xlabel=f"PC1 ({explained[0]:.0%})")
axes[0].set_ylabel(f"PC2 ({explained[1]:.0%})")
axes[0].legend(title="Group", fontsize=8)
fig.suptitle(DISPLAY_ERA)
fig.savefig(era_output / "clustering_methods.png", dpi=160)
plt.show()
group_table.to_csv(era_output / "clustering_assignments.csv", index=False)
agreement = pd.DataFrame(
    [
        {
            "method_1": a,
            "method_2": b,
            "adjusted_rand": adjusted_rand_score(
                labels_by_method[a], labels_by_method[b]
            ),
        }
        for a, b in combinations(labels_by_method, 2)
    ]
)
agreement.to_csv(era_output / "clustering_agreement.csv", index=False)
display(agreement.round(3))
for i, j in combinations(range(len(assignment)), 2):
    together = [
        name
        for name, labels in labels_by_method.items()
        if labels[i] == labels[j]
    ]
    if 0 < len(together) < 3:
        print(
            f"{group_table.facility.iloc[i]} and {group_table.facility.iloc[j]} share a group under {', '.join(together)} only."
        )
        break


# ### How sensitive are the groups to scaling?
# 
# The seed, facility types and number of groups stay fixed. Min–max scaling gives each feature a range of one. Z-scores give each feature a standard deviation of one. Group labels are matched before counting changes. Silhouette is measured within each scaling.

# In[ ]:


from pyspark.ml.feature import MinMaxScaler
mm=MinMaxScaler(inputCol='profile',outputCol='minmax').fit(assembled).transform(assembled)
mm_model=KMeans(k=chosen_k,seed=SEED,featuresCol='minmax').fit(mm)
mm_rows=mm_model.transform(mm).orderBy('facility').select('facility','prediction','minmax').collect()
assert [r.facility for r in mm_rows]==cluster_profiles.facility.tolist()
mm_labels=np.array([r.prediction for r in mm_rows])
aligned_mm=match_labels(assignment,mm_labels)
scale_table=pd.DataFrame({'facility':cluster_profiles.facility,'z_score_group':assignment,'minmax_group':mm_labels,'minmax_matched':aligned_mm})
scale_table['changed']=assignment!=aligned_mm
scale_table.to_csv(era_output/'scaling_assignments.csv',index=False)
scale_summary=pd.DataFrame([dict(types=len(assignment),changed=int(scale_table.changed.sum()),adjusted_rand=adjusted_rand_score(assignment,mm_labels),z_silhouette=silhouette_score(profile_vectors,assignment),minmax_silhouette=silhouette_score(np.stack([r.minmax.toArray() for r in mm_rows]),mm_labels))])
scale_summary.to_csv(era_output/'scaling_comparison.csv',index=False)
display(scale_summary.round(3))


# ## Chapter 7: Violation checklist recommendations
# 
# Use earlier citation history to recommend up to five items for a later checklist. Compare implicit alternating least squares, item cosine similarity, user cosine similarity, text similarity and item popularity. Use a separate cold-start cohort for facilities without usable history. Report top-five precision and hit rate.
# 
# A user is a licence and an item is a citation code. User-based filtering finds licences with similar histories. Item-based filtering links codes that occur across similar histories. ALS estimates latent factors from licence–item interactions. FP-growth counts combinations within training inspections.

# ### Compare three ways to rank violation items
# 
# Build licence–item interactions from earlier failed inspections. Compare item-based cosine, ALS and popularity on later, previously unseen citations, and read the cold-start baseline separately.

# In[ ]:


# Build licence–item interactions from earlier failed inspections.
from pyspark.ml.recommendation import ALS

# Parse each citation once and retain distinct inspection counts.
citations = (
    scored.filter(
        (F.col("failed") == 1)
        & (F.col("licence") > 0)
        & F.col("violations").isNotNull()
    )
    .select(
        "inspection_id",
        "date",
        "licence",
        F.explode(F.split("violations", "[|]")).alias("citation"),
    )
    .withColumn(
        "item",
        F.expr(
            "try_cast(regexp_extract(citation, '^[ ]*([0-9]+)[.]', 1) as int)"
        ),
    )
    .withColumn(
        "title",
        F.regexp_extract(
            "citation",
            r"^\s*\d+[.]\s*(.*?)(?:\s*[-]\s*Comments|$)",
            1,
        ),
    )
    .filter(F.col("item") > 0)
    .cache()
)
history_pairs = (
    citations.filter(F.col("date") < VALIDATION_START)
    .groupBy("licence", "item")
    .agg(F.countDistinct("inspection_id").alias("citations"))
    .cache()
)
future_pairs = (
    citations.filter(F.col("date") >= TEST_START)
    .select("licence", "item")
    .distinct()
)
train_pairs = history_pairs.toPandas()
held_pairs = future_pairs.toPandas()
if train_pairs.empty or held_pairs.empty:
    raise ValueError(
        "The recommender needs parsed violation citations in training and test."
    )
item_names = (
    citations.filter(F.col("date") < VALIDATION_START)
    .groupBy("item")
    .agg(F.max("title").alias("title"))
    .toPandas()
    .set_index("item")
    .title.to_dict()
)
owned = train_pairs.groupby("licence").item.agg(set).to_dict()
targets = {
    licence: set(items) - owned.get(licence, set())
    for licence, items in held_pairs.groupby("licence").item
}
eligible = sorted(
    licence for licence, relevant in targets.items() if relevant
)
warm = [licence for licence in eligible if licence in owned]
cold = [licence for licence in eligible if licence not in owned]
print(
    f"Training pairs: {len(train_pairs):,}; test pairs: {len(held_pairs):,}; training item codes: {train_pairs.item.nunique()}."
)
print(
    f"Evaluable licences with at least one new citation: {len(warm):,} warm and {len(cold):,} cold."
)

item_counts = train_pairs.groupby("item").licence.nunique()
popularity = sorted(
    item_counts.index, key=lambda item: (-item_counts[item], item)
)
frequent = sorted(item_counts[item_counts >= 20].index)
if not frequent:
    raise ValueError(
        "No citation item has at least 20 training licences."
    )
binary = (
    pd.crosstab(train_pairs.licence, train_pairs.item)
    .reindex(columns=frequent, fill_value=0)
    .to_numpy(dtype=float)
    > 0
).astype(float)
norms = np.linalg.norm(binary, axis=0)
similarity = (binary.T @ binary) / np.outer(norms, norms)
item_position = {item: i for i, item in enumerate(frequent)}
TOP_K = 5


def popular_list(licence):
    return [
        item
        for item in popularity
        if item not in owned.get(licence, set())
    ][:TOP_K]


def similar_list(licence):
    seen = owned.get(licence, set())
    indices = [
        item_position[item]
        for item in seen
        if item in item_position
    ]
    if not indices:
        return popular_list(licence)
    strengths = similarity[indices].sum(axis=0)
    ranked = sorted(
        frequent,
        key=lambda item: (-strengths[item_position[item]], item),
    )
    return [item for item in ranked if item not in seen][:TOP_K]


als_training = history_pairs.select(
    F.col("licence").cast("int"), "item", "citations"
)
als = ALS(
    userCol="licence",
    itemCol="item",
    ratingCol="citations",
    implicitPrefs=True,
    rank=8,
    maxIter=10,
    regParam=0.1,
    alpha=10.0,
    numUserBlocks=4,
    numItemBlocks=4,
    seed=SEED,
    nonnegative=True,
    coldStartStrategy="drop",
    checkpointInterval=-1,
).fit(als_training)
# Rank the full learned catalogue so filtering earlier items cannot truncate the shortlist.
als_ranks = defaultdict(list)
for row in (
    als.recommendForAllUsers(len(popularity))
    .select("licence", "recommendations")
    .collect()
):
    if row.licence in targets:
        als_ranks[row.licence] = [
            int(entry.item) for entry in row.recommendations
        ]


def als_list(licence):
    return [
        item
        for item in als_ranks[licence]
        if item not in owned[licence]
    ][:TOP_K]


def ranking_metrics(name, recommend, licences, cohort):
    matches = np.array(
        [
            len(set(recommend(licence)) & targets[licence])
            for licence in licences
        ]
    )
    return {
        "method": name,
        "cohort": cohort,
        "licences": len(licences),
        "precision_at_5": (
            matches.mean() / TOP_K if len(matches) else np.nan
        ),
        "hit_rate_at_5": (
            (matches > 0).mean() if len(matches) else np.nan
        ),
    }


recommender_results = pd.DataFrame(
    [
        ranking_metrics(
            "Item-based cosine", similar_list, warm, "With history"
        ),
        ranking_metrics(
            "ALS implicit", als_list, warm, "With history"
        ),
        ranking_metrics(
            "Popularity", popular_list, warm, "With history"
        ),
        ranking_metrics(
            "Popularity", popular_list, cold, "Cold start"
        ),
    ]
)
recommender_results.to_csv(
    era_output / "recommender.csv", index=False
)
display(recommender_results.round(4))


# ### Evaluate user-based and content-based recommendations
# 
# Use cosine similarity between licence histories and TF-IDF similarity between violation descriptions. Evaluate both on the original held-out licences. FP-growth also searches training inspections for frequent citation combinations and reports association rules separately.

# In[ ]:


from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from pyspark.ml.fpm import FPGrowth

all_licences = sorted(owned)
user_rows = {licence: i for i, licence in enumerate(all_licences)}
item_ids = sorted(popularity)
item_cols = {item: i for i, item in enumerate(item_ids)}
observed = csr_matrix(
    (
        np.ones(len(train_pairs)),
        (train_pairs.licence.map(user_rows), train_pairs.item.map(item_cols)),
    ),
    shape=(len(user_rows), len(item_cols)),
)
unit_profiles = normalize(observed, axis=1)
descriptions = [item_names.get(item) or f'code_{item}' for item in item_ids]
descriptors = TfidfVectorizer(stop_words='english', ngram_range=(1, 2)).fit_transform(descriptions)


def user_based_list(licence):
    row = user_rows[licence]
    similarity_to_user = (unit_profiles @ unit_profiles[row].T).toarray().ravel()
    similarity_to_user[row] = 0
    neighbors = np.argsort(-similarity_to_user, kind='stable')[:30]
    affinity = np.asarray(observed[neighbors].T @ similarity_to_user[neighbors]).ravel()
    scores = sorted(
        item_ids, key=lambda item: (-affinity[item_cols[item]], -item_counts[item], item)
    )
    return [item for item in scores if item not in owned[licence]][:TOP_K]


def content_list(licence):
    seen = [item_cols[item] for item in owned[licence]]
    item_affinity = (descriptors @ descriptors[seen].T).sum(axis=1).A1
    ranked = sorted(
        item_ids, key=lambda item: (-item_affinity[item_cols[item]], -item_counts[item], item)
    )
    return [item for item in ranked if item not in owned[licence]][:TOP_K]


recommender_results = pd.concat(
    [
        recommender_results,
        pd.DataFrame(
            [
                ranking_metrics('User-based cosine', user_based_list, warm, 'With history'),
                ranking_metrics('Content-based TF-IDF', content_list, warm, 'With history'),
            ]
        ),
    ],
    ignore_index=True,
)
recommender_results.to_csv(era_output / 'recommender.csv', index=False)
display(recommender_results.round(4))

baskets = (
    citations.filter(F.col('date') < VALIDATION_START)
    .groupBy('inspection_id')
    .agg(F.collect_set('item').alias('items'))
)
patterns = FPGrowth(itemsCol='items', minSupport=0.06, minConfidence=0.30, numPartitions=4).fit(
    baskets
)
rules = patterns.associationRules.orderBy(F.desc('lift'), F.desc('support')).limit(25).toPandas()
rules.to_csv(era_output / 'violation_association_rules.csv', index=False)
display(rules.head(8).round(3))


# ## Chapter 8: Historical Spark Streaming replay
# 
# A live stream is continuously arriving and potentially unbounded. This is a bounded replay of archived inspection counts. A Spark DStream represents each interval as an RDD. The queue source feeds chronological batches into stateless filter, map and reduce operations. foreachRDD sends the aggregated counts back to the notebook, and assertions reconcile every native batch to the archived counts.
# 
# One micro-batch contains up to six months. The reference replay accumulates state and computes a two-batch window, about 12 months apart from partial batches. On systems with Hadoop checkpoint support the notebook also runs updateStateByKey and reduceByKeyAndWindow inside Spark. Windows without Hadoop winutils still runs the native stateless stream and verifies cumulative and window calculations in the reference replay.
# 
# Spark Streaming can ingest files, sockets and supported message queues. This notebook queues historical data to avoid requiring an external server in Jupyter. Durable input, checkpoint recovery after a deliberate restart and latency measurement are production concerns. A live TCP WordCount demonstration needs the external server and spark-submit used in the lecture.
# 
# The optional restart exercise uses a durable file source and the same checkpoint across two Structured Streaming starts. This complements the DStream replay.
# 
# A receiver collects incoming records on a worker. A direct Kafka source tracks offsets in topic partitions. This replay feeds archived counts to a queue. Metadata checkpoints preserve stream progress and configuration. Data checkpoints save computed partitions for recovery of state.

# ### Replay the batches and reconcile their counts
# 
# Aggregate visits by month and replay them through the native Spark DStream. Compare each batch with the archived counts. The cumulative and rolling lines use the count totals as their denominators.

# In[ ]:


monthly = (
    scored.groupBy("year_month")
    .agg(
        F.count("*").alias("inspections"),
        F.sum("failed").alias("failures"),
    )
    .orderBy("year_month")
    .toPandas()
)
observed_months = pd.period_range(
    monthly.year_month.iloc[0],
    monthly.year_month.iloc[-1],
    freq="M",
)
monthly = (
    monthly.set_index("year_month")
    .reindex(observed_months.astype(str), fill_value=0)
    .rename_axis("year_month")
    .reset_index()
)
monthly.to_csv(era_output / "monthly_counts.csv", index=False)
batches = []
for offset in range(0, len(monthly), 6):
    part = monthly.iloc[offset : offset + 6]
    batches.append(
        (
            str(part.year_month.iloc[-1]),
            int(part.inspections.sum()),
            int(part.failures.sum()),
        )
    )


def add_counts(left, right):
    return (left[0] + right[0], left[1] + right[1])


def update_state(values, previous):
    return reduce(add_counts, values, previous or (0, 0))


prior_state = (0, 0)
recent = deque(maxlen=2)
replay = []
for month, inspections, failures in batches:
    pair = (inspections, failures)
    prior_state = update_state([pair], prior_state)
    recent.append(pair)
    window = reduce(add_counts, recent, (0, 0))
    replay.append(
        {
            "batch_end": month,
            "cumulative_inspections": prior_state[0],
            "cumulative_failures": prior_state[1],
            "cumulative_rate": prior_state[1] / prior_state[0],
            "window_rate": (
                window[1] / window[0] if window[0] else np.nan
            ),
        }
    )
assert prior_state == (
    number_of_scored_inspections,
    number_of_failed_inspections,
)
replay_results = pd.DataFrame(replay)
replay_results.to_csv(era_output / "stream_replay.csv", index=False)

hadoop_home = os.environ.get("HADOOP_HOME")
supports_checkpoints = os.name != "nt" or bool(
    hadoop_home
    and (Path(hadoop_home) / "bin/winutils.exe").is_file()
)
run_native = RUN_NATIVE_DSTREAM is not False
native_status = "Reference replay verified; native DStream disabled by configuration"
if run_native:
    from tempfile import mkdtemp
    from threading import Event
    from pyspark.streaming import StreamingContext

    interval = 2
    session = StreamingContext(spark.sparkContext, interval)
    if supports_checkpoints:
        checkpoint_dir = Path(mkdtemp(prefix="dstream_"))
        session.checkpoint(checkpoint_dir.resolve().as_posix())
    queue = [
        spark.sparkContext.parallelize([(i, n, f)], 1)
        for i, (_, n, f) in enumerate(batches)
    ]
    incoming = session.queueStream(queue, oneAtATime=True)
    keyed = incoming.filter(lambda row: row[1] > 0).map(
        lambda row: (row[0], (row[1], row[2]))
    )
    collected, cumulative_outputs, rolling_outputs = [], [], []
    all_received = Event()

    def collect_batches(rdd):
        collected.extend(rdd.collect())
        if len(collected) == len(batches):
            all_received.set()

    keyed.reduceByKey(add_counts, numPartitions=1).foreachRDD(
        collect_batches
    )
    if supports_checkpoints:
        by_total = keyed.map(lambda row: ("all", row[1]))
        by_total.updateStateByKey(
            update_state, numPartitions=1
        ).foreachRDD(
            lambda rdd: cumulative_outputs.extend(
                rdd.values().collect()
            )
        )
        by_total.reduceByKeyAndWindow(
            add_counts,
            None,
            2 * interval,
            interval,
            numPartitions=1,
        ).foreachRDD(
            lambda rdd: rolling_outputs.extend(
                rdd.values().collect()
            )
        )
    try:
        session.start()
        completed = all_received.wait(
            timeout=interval * len(queue) + 90
        )
    finally:
        session.stop(stopSparkContext=False, stopGraceFully=True)
    expected_batches = [
        (i, (n, f)) for i, (_, n, f) in enumerate(batches)
    ]
    assert (
        completed and sorted(collected) == expected_batches
    ), "Native DStream batches disagree with archived counts."
    if supports_checkpoints:
        assert (
            cumulative_outputs
            and cumulative_outputs[-1] == prior_state
        )
        assert rolling_outputs
        native_status = "Native DStream batches, checkpointed state and reference totals verified"
    else:
        native_status = "Native DStream batch counts verified; cumulative and window state verified in reference replay"
print(
    native_status,
    "|",
    len(batches),
    "micro-batches |",
    f"{number_of_failed_inspections:,}/{number_of_scored_inspections:,} = {rate:.2%}",
)
fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
x = pd.to_datetime(replay_results.batch_end)
ax.plot(
    x,
    replay_results.cumulative_rate * 100,
    marker=".",
    label="Cumulative",
)
ax.plot(
    x,
    replay_results.window_rate * 100,
    marker=".",
    label="Two-batch window",
)
ax.set(
    title=f"{DISPLAY_ERA} · Historical replay",
    xlabel="Batch end month",
    ylabel="Failure rate (%)",
)
ax.legend()
fig.savefig(
    era_output / "stream_replay.png", dpi=160, bbox_inches="tight"
)
plt.show()


# ### Restart a stream using the same checkpoint
# 
# The optional file-source test restarts Structured Streaming after adding a second file. The batch-ID sink verifies that each archived batch appears exactly once. Enable it on a system with working Spark checkpoint storage.

# In[ ]:


if RUN_CHECKPOINT_EXERCISE:
    from uuid import uuid4

    exercise = (era_output / ('stream_recovery_' + uuid4().hex[:8])).resolve()
    incoming, checkpoint, sink = (exercise / name for name in ('input','checkpoint','sink'))
    incoming.mkdir(parents=True)
    sink.mkdir()

    def write_recovery_batch(frame, batch_id):
        # Retry-safe sink keyed by Spark's persistent batch identifier.
        destination = sink / f'{batch_id:04}.json'
        if not destination.exists():
            rows = [r.asDict() for r in frame.orderBy('month').collect()]
            temporary = destination.with_suffix('.tmp')
            temporary.write_text(json.dumps(rows),encoding='utf-8')
            temporary.replace(destination)

    def run_available():
        source = (spark.readStream.schema('month string, inspections long, failures long')
                  .json(incoming.as_posix()))
        job = (source.writeStream.option('checkpointLocation',checkpoint.as_posix())
               .foreachBatch(write_recovery_batch).trigger(availableNow=True).start())
        try:
            if not job.awaitTermination(120):
                raise TimeoutError('The Structured Streaming exercise timed out.')
        finally:
            if job.isActive:
                job.stop()

    demo_rows = [{'month':month,'inspections':n,'failures':f} for month,n,f in batches[:2]]
    (incoming/'first.json').write_text(json.dumps(demo_rows[0]),encoding='utf-8')
    run_available()
    (incoming/'second.json').write_text(json.dumps(demo_rows[1]),encoding='utf-8')
    run_available()
    emitted = [row for file in sink.glob('*.json') for row in json.loads(file.read_text(encoding='utf-8'))]
    assert sorted(emitted,key=lambda row:row['month']) == demo_rows
    print('Restarted from the same checkpoint. Each input batch appeared exactly once in the sink.')
else:
    print('Set RUN_CHECKPOINT_EXERCISE=True on a Spark host with a working checkpoint filesystem to run the restart example.')


# ### Forecast monthly inspection volume with linear regression and SVR
# 
# Use scored monthly volume as a numeric target. Compare linear and support vector regression with last year’s count. Lagged counts use earlier observed months only, so this is a one-month-ahead evaluation.

# In[ ]:


# The archive boundaries can cut a calendar month short.
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler as sklearn_scaler
from sklearn.svm import SVR

# Monthly scored visit count is a continuous planning target for this exercise.
counts = monthly.copy()
counts['month'] = pd.PeriodIndex(counts.year_month,freq='M')
# Calendar boundaries of the archive can give the first and last month incomplete coverage.
counts = counts.iloc[1:-1].copy()
counts['lag1'] = counts.inspections.shift(1)
counts['lag12'] = counts.inspections.shift(12)
counts['month_sin'] = np.sin(2*np.pi*counts.month.dt.month/12)
counts['month_cos'] = np.cos(2*np.pi*counts.month.dt.month/12)
counts = counts.dropna()
train_months, test_months = counts.iloc[:-12], counts.iloc[-12:]
features_month = ['lag1','lag12','month_sin','month_cos']
predicted_volume = {'Same month last year':test_months.lag12.to_numpy()}
for name, reg in {'Linear regression':LinearRegression(),
                  'RBF support vector regression':make_pipeline(sklearn_scaler(),SVR(C=400,epsilon=40))}.items():
    reg.fit(train_months[features_month],train_months.inspections)
    predicted_volume[name] = reg.predict(test_months[features_month]).clip(min=0)
volume_metrics = pd.DataFrame([{'method':name,'test_months':len(test_months),
                                'mae_visits':mean_absolute_error(test_months.inspections, predicted),
                                'rmse_visits':np.sqrt(mean_squared_error(test_months.inspections,predicted))}
                               for name,predicted in predicted_volume.items()])
volume_metrics.to_csv(era_output/'monthly_volume_regression.csv',index=False)
display(volume_metrics.round(1))


# ## Chapter 9: Visualizing inspection outcomes
# 
# A failure rate can rise even when the number of failures falls. Read the rates alongside scored visit counts. The maps use Chicago’s supplied community-area boundaries and the same color bands in both periods.

# ### Read trends, distributions and differences in one view
# 
# The annual line shows failure share. Stacked bars give the number of scored visits behind each year’s rate. The two histograms show how bin width changes the apparent shape of the same distribution. The heatmap leaves sparse groups blank.

# In[ ]:


# Read trends, distributions and differences in one view.
type_totals = (
    counts_by_facility_and_year.groupby("facility")
    .inspections.sum()
    .nlargest(10)
    .index
)
heat = counts_by_facility_and_year[
    counts_by_facility_and_year.facility.isin(type_totals)
].copy()
heat.loc[heat.inspections < 30, "failure_rate"] = np.nan
matrix = heat.pivot(
    index="facility", columns="year", values="failure_rate"
).reindex(type_totals)
by_year_outcome = (
    scored.groupBy("year", "outcome")
    .count()
    .toPandas()
    .pivot(index="year", columns="outcome", values="count")
    .reindex(columns=SCORED)
    .fillna(0)
)
fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
axes[0, 0].errorbar(
    yearly.year,
    yearly.rate * 100,
    yerr=yearly.margin_95 * 100,
    marker="o",
    capsize=3,
)
axes[0, 0].set(
    title="Failure rate by year",
    xlabel="Year (2018 is partial)",
    ylabel="Failure rate (%)",
)
axes[0, 0].grid(alpha=0.2)
by_year_outcome.plot.bar(
    stacked=True, color=[COLORS[s] for s in SCORED], ax=axes[0, 1], rot=0
)
axes[0, 1].set(title="Scored outcome counts", xlabel="Year", ylabel="Visits")
im = axes[1, 0].imshow(
    matrix.to_numpy() * 100, aspect="auto", cmap="YlOrRd", vmin=0
)
axes[1, 0].set(
    xticks=range(len(matrix.columns)),
    xticklabels=matrix.columns,
    yticks=range(len(matrix.index)),
    yticklabels=[label.title() for label in matrix.index],
    title="Failure rate by type · cells with ≥30 visits",
    xlabel="Year",
)
axes[1, 0].tick_params(axis="y", labelsize=7)
fig.colorbar(im, ax=axes[1, 0], label="Failure rate (%)", shrink=0.85)
for bins, alpha in [(5, 0.28), (10, 0.64)]:
    axes[1, 1].hist(
        cluster_profiles.failure_rate * 100,
        bins=bins,
        alpha=alpha,
        label=f"{bins} bins",
    )
axes[1, 1].set(
    title="Distribution across clustered facility types",
    xlabel="Facility failure rate (%)",
    ylabel="Facility types",
)
axes[1, 1].legend()
fig.suptitle(DISPLAY_ERA)
fig.savefig(
    era_output / "outcomes_and_facility_profiles.png",
    dpi=160,
    bbox_inches="tight",
)
plt.show()


# ### Which facility types account for the most visits?
# 
# Bars count inspections. The labels give failure shares within each facility type. The citation histogram counts distinct parsed codes per inspection among visits with at least one parsed code. Visits without usable citation text fall outside that denominator.

# In[ ]:


volume_table = counts_by_facility_and_year.groupby('facility')[
    ['inspections', 'failures']].sum().nlargest(10, 'inspections').sort_values('inspections')
volume_table['failure_share'] = volume_table.failures/volume_table.inspections
volume_table.to_csv(era_output/'facility_volume.csv')
fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
bars = ax.barh(volume_table.index.str.title(), volume_table.inspections)
ax.bar_label(bars, labels=[
             f'{x:.1%} failed' for x in volume_table.failure_share], padding=3)
ax.set(xlabel='Scored visits', title=DISPLAY_ERA,
       xlim=(0, volume_table.inspections.max()*1.25))
fig.savefig(era_output/'facility_volume.png', dpi=150)
plt.show()
hist = citation_per_visit.groupBy(
    'cited_items').count().orderBy('cited_items').toPandas()
hist.to_csv(era_output/'citation_count_distribution.csv', index=False)
fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
ax.bar(hist.cited_items, hist['count'])
ax.set(xlabel='Distinct citation codes per inspection', ylabel='Visits',
       title=f'{DISPLAY_ERA} · {hist["count"].sum():,} visits with parsed codes')
fig.savefig(era_output/'citation_count_distribution.png', dpi=150)
plt.show()


# ### Trace outcome flows and related citation codes
# 
# Follow the ribbons from facility types to the three outcomes and use the pie for overall proportions. The heatmap and network show which violation codes occur in similar licence histories within this era.

# In[ ]:


# Flow ribbons, proportions and a co-citation network all reuse observed aggregates.
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as DrawPath

top = list(type_totals[:5])
flows = (
    scored.filter(F.col("facility").isin(top))
    .groupBy("facility", "outcome")
    .count()
    .toPandas()
    .pivot(index="facility", columns="outcome", values="count")
    .reindex(index=top, columns=SCORED)
    .fillna(0)
)
scale = float(flows.to_numpy().sum())
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
left = {
    name: float(value) / scale
    for name, value in (flows.sum(axis=1).cumsum() - flows.sum(axis=1)).items()
}
right = {
    name: float(value) / scale
    for name, value in (flows.sum().cumsum() - flows.sum()).items()
}
for facility in top:
    axes[0].text(
        -0.03,
        left[facility] + flows.loc[facility].sum() / scale / 2,
        facility.title(),
        va="center",
        ha="right",
        fontsize=8,
    )
    for outcome in SCORED:
        height = flows.loc[facility, outcome] / scale
        lo, ro = left[facility], right[outcome]
        verts = [
            (0, lo),
            (0.45, lo),
            (0.55, ro),
            (1, ro),
            (1, ro + height),
            (0.55, ro + height),
            (0.45, lo + height),
            (0, lo + height),
            (0, lo),
        ]
        path = DrawPath(verts, [1, 4, 4, 4, 2, 4, 4, 4, 79])
        axes[0].add_patch(
            PathPatch(
                path, facecolor=COLORS[outcome], alpha=0.55, edgecolor="white", lw=0.4
            )
        )
        left[facility] += height
        right[outcome] += height
axes[0].set(
    xlim=(-0.52, 1.02), ylim=(0, 1), title="Flows from five largest types to outcomes"
)
axes[0].axis("off")
shares = by_year_outcome.sum()
axes[1].pie(
    shares,
    labels=["Pass", "Conditional pass", "Fail"],
    autopct="%1.1f%%",
    colors=[COLORS[s] for s in SCORED],
    textprops={"fontsize": 9},
)
axes[1].set_title("Scored outcome mix")
fig.savefig(era_output / "sankey_and_outcome_pie.png", dpi=160, bbox_inches="tight")
plt.show()

top_items = [item for item in popularity if item in item_position][:12]
index = [item_position[item] for item in top_items]
item_map = similarity[np.ix_(index, index)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
im = axes[0].imshow(item_map, cmap="Blues", vmin=0, vmax=1)
axes[0].set(
    xticks=range(len(index)),
    yticks=range(len(index)),
    xticklabels=top_items,
    yticklabels=top_items,
    title="Cosine similarity of cited items",
    xlabel="Violation item code",
    ylabel="Violation item code",
)
fig.colorbar(im, ax=axes[0], shrink=0.75)
positions = np.column_stack(
    (
        np.cos(np.linspace(0, 2 * np.pi, len(index), endpoint=False)),
        np.sin(np.linspace(0, 2 * np.pi, len(index), endpoint=False)),
    )
)
edges = sorted(
    (item_map[a, b], a, b) for a in range(len(index)) for b in range(a + 1, len(index))
)[-14:]
for strength, a, b in edges:
    axes[1].plot(
        positions[[a, b], 0],
        positions[[a, b], 1],
        lw=1 + 3 * strength,
        alpha=0.55,
        color="#647C96",
    )
if len(positions):
    axes[1].scatter(positions[:, 0], positions[:, 1], s=220, color="#34587D")
for item, (x, y) in zip(top_items, positions):
    axes[1].text(x, y, str(item), ha="center", va="center", color="white", fontsize=8)
axes[1].set(
    xlim=(-1.22, 1.22),
    ylim=(-1.22, 1.22),
    title="Strongest co-citation links",
    aspect="equal",
)
axes[1].axis("off")
fig.savefig(
    era_output / "citation_similarity_network.png", dpi=160, bbox_inches="tight"
)
plt.show()

terms = pd.DataFrame(
    {"item": top_items, "training_licences": [int(item_counts[i]) for i in top_items]}
)
terms["citation_description"] = terms.item.map(item_names)
display(
    HTML(
        "<details><summary>Explore the violation item labels and training counts</summary>"
        + terms.to_html(index=False, escape=True)
        + "</details>"
    )
)


# ### Compare inspection volume and failure rate
# 
# Read rectangle area as the share of scored visits across the displayed types and color as the type’s failure rate. If Plotly is installed, this cell also exports an interactive Sankey.

# In[ ]:


# A nested rectangular view retains exact area and supplies labels for the largest categories.
volume = (
    counts_by_facility_and_year.groupby('facility')[['inspections', 'failures']]
    .sum()
    .nlargest(10, 'inspections')
)
volume['rate'] = volume.failures / volume.inspections
width_share = volume.inspections / volume.inspections.sum()
fig, ax = plt.subplots(figsize=(10, 2.8), layout='constrained')
cmap = plt.get_cmap('YlOrRd')
norm = plt.Normalize(0, max(0.35, float(volume.rate.max())))
for facility, left, fraction in zip(
    volume.index, (width_share.cumsum() - width_share), width_share
):
    ax.add_patch(
        Rectangle(
            (left, 0),
            fraction,
            1,
            facecolor=cmap(norm(volume.loc[facility, 'rate'])),
            edgecolor='white',
        )
    )
    if fraction >= 0.06:
        ax.text(
            left + fraction / 2,
            0.5,
            facility.title().replace(' ', '\n', 1),
            va='center',
            ha='center',
            fontsize=8,
        )
ax.set(xlim=(0, 1), ylim=(0, 1), title='Treemap strip · area = scored visits, color = failure rate')
ax.axis('off')
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='Failure rate', shrink=0.85)
fig.savefig(era_output / 'facility_treemap.png', dpi=160, bbox_inches='tight')
plt.show()

# Plotly and Jupyter widget support are optional for a fully offline Run All.
try:
    import plotly.graph_objects as go
except ImportError:
    print('Static flow figure is shown above. Install plotly for the optional interactive HTML.')
else:
    links = [(a, b, int(flows.iloc[a, b])) for a in range(len(flows)) for b in range(3)]
    chart = go.Figure(
        go.Sankey(
            node={'label': top + SCORED},
            link={
                'source': [a for a, b, n in links],
                'target': [len(top) + b for a, b, n in links],
                'value': [n for a, b, n in links],
            },
        )
    )
    chart.update_layout(title=f'{DISPLAY_ERA} · Facility-to-outcome inspection flows')
    chart.write_html(str(era_output / 'inspection_flows.html'), include_plotlyjs=True)
    print('Interactive Sankey saved to', era_output / 'inspection_flows.html')


# ### Streamgraph, word frequency and interactive flows
# 
# The streamgraph emphasizes the changing mix and volume of scored outcomes. Its wavy baseline is a visual aid. Use the earlier stacked bars to read exact totals. The word cloud summarizes citation **headings** in failed visits, with common words excluded and comments omitted. It highlights vocabulary, while the citation-code tables support exact comparisons. In the interactive diagram, hover over a flow to see the number of inspections it represents. The tooltip works without a third-party plotting package.

# ### Check the outcome totals and explore additional views
# 
# Recalculate the scored counts independently from the CSV. Then explore the streamgraph, the most frequent words in violation headings, and the interactive flow counts.

# In[ ]:


from collections import Counter
from html import escape

# Independent CSV regrouping also checks the Spark batch totals a second way.
plot_data = pd.read_csv(
    period_csv_file,
    usecols=lambda name: name in {'date', 'Inspection Date', 'Results', 'Violations'},
    escapechar=chr(92),
    doublequote=False,
)
dates = (
    pd.to_datetime(plot_data['date'], errors='coerce')
    if 'date' in plot_data
    else pd.to_datetime(
        plot_data['Inspection Date'], format='%m/%d/%Y', errors='coerce'
    )
)
mask = (dates < CHANGE) if ERA == 'before' else (dates >= CHANGE)
plot_data = plot_data.loc[mask & plot_data.Results.isin(SCORED)].copy()
plot_data['month'] = dates.loc[plot_data.index].dt.to_period('M')
stream_mix = pd.crosstab(plot_data.month, plot_data.Results).reindex(
    columns=SCORED, fill_value=0
)
assert (
    int(stream_mix.to_numpy().sum()) == number_of_scored_inspections
    and int(stream_mix['Fail'].sum()) == number_of_failed_inspections
)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout='constrained')
axes[0].stackplot(
    stream_mix.index.to_timestamp(),
    *(stream_mix[s] for s in SCORED),
    colors=[COLORS[s] for s in SCORED],
    labels=['Pass', 'Conditional pass', 'Fail'],
    baseline='wiggle',
)
axes[0].set(
    title='Scored outcomes by month',
    xlabel='Inspection month',
    ylabel='Visits (floating baseline)',
)
axes[0].legend(loc='upper right', fontsize=8)
terms = Counter()
stop_words = {
    'and',
    'the',
    'for',
    'with',
    'from',
    'that',
    'have',
    'used',
    'proper',
    'must',
    'are',
    'not',
    'out',
    'all',
    'under',
    'only',
    'comments',
}
for violation in plot_data.loc[plot_data.Results.eq('Fail'), 'Violations'].dropna():
    for entry in violation.split('|'):
        heading = re.match(
            r'^\s*\d+[.]\s*(.*?)(?:\s*[-]\s*Comments|$)', entry, re.I | re.S
        )
        if heading:
            terms.update(
                w
                for w in set(re.findall(r'[a-z]{3,}', heading.group(1).lower()))
                if w not in stop_words
            )
popular_words = sorted(terms.items(), key=lambda term: (-term[1], term[0]))[:12]
for i, (word, frequency) in enumerate(popular_words):
    font = 9 + 8 * np.sqrt(frequency / popular_words[0][1])
    x, y = 0.17 + (i % 3) * 0.33, 0.83 - (i // 3) * 0.20
    axes[1].text(
        x,
        y,
        word,
        transform=axes[1].transAxes,
        ha='center',
        va='center',
        fontsize=font,
        color=['#2D6183', '#8B472A', '#3F785F'][i % 3],
    )
axes[1].set_title('Frequent words in violation headings')
axes[1].axis('off')
fig.suptitle(DISPLAY_ERA)
fig.savefig(era_output / 'streamgraph_and_word_cloud.png', dpi=160, bbox_inches='tight')
plt.show()

total_flow = float(flows.to_numpy().sum())
left = {
    name: 26 + 246 * float(start) / total_flow
    for name, start in (flows.sum(axis=1).cumsum() - flows.sum(axis=1)).items()
}
right = {
    name: 26 + 246 * float(start) / total_flow
    for name, start in (flows.sum().cumsum() - flows.sum()).items()
}
labels = []
ribbons = []
for facility in flows.index:
    y = left[facility] + 123 * flows.loc[facility].sum() / total_flow
    labels.append(
        f'<text x="174" y="{y:.1f}" text-anchor="end" font-size="9" dominant-baseline="middle">{escape(facility.title())}</text>'
    )
    for status in SCORED:
        count = int(flows.loc[facility, status])
        h = 246 * count / total_flow
        l, r = left[facility], right[status]
        ribbon = f'M 187 {l} C 310 {l}, 360 {r}, 490 {r} L 490 {r+h} C 360 {r+h}, 310 {l+h}, 187 {l+h} Z'
        tip = f'{facility.title()} → {status}: {count:,} scored inspections'
        ribbons.append(
            f'<path tabindex="0" d="{ribbon}" fill="{COLORS[status]}" fill-opacity=".58" stroke="#fff" stroke-width=".3"><title>{escape(tip)}</title></path>'
        )
        left[facility] += h
        right[status] += h
for status in SCORED:
    label_y = right[status] - 123 * flows[status].sum() / total_flow
    labels.append(
        f'<text x="499" y="{label_y:.1f}" font-size="10" dominant-baseline="middle">{escape(status)}</text>'
    )
svg = (
    '<svg viewBox="0 0 625 290" width="100%" role="img" aria-label="Inspection flows, five largest facility types">'
    + ''.join(ribbons + labels)
    + '</svg>'
)
display(
    HTML(
        '<details><summary>Explore the five largest facility types and their outcomes</summary>'
        + svg
        + '</details>'
    )
)


# ### Map the 77 Chicago community areas
# 
# Assign each scored visit with coordinates to its official polygon. Save a map and a complete area table showing counts and rates. Both notebooks use fixed color bands and the same 300-visit default. Grey represents limited coverage.

# In[ ]:


from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import PathPatch

if GEOJSON_PATH:
    boundary_file = Path(GEOJSON_PATH).expanduser()
else:
    boundary_candidates = [
        submission_root / 'data' / 'geography' / 'community_areas.geojson',
        CWD / 'community_areas.geojson',
        submission_root.parent / 'community_areas.geojson',
        period_csv_file.parent / 'community_areas.geojson',
    ]
    boundary_file = next((p for p in boundary_candidates if p.is_file()), None)
if boundary_file is None or not boundary_file.is_file():
    raise FileNotFoundError('Set GEOJSON_PATH to the supplied community_areas.geojson.')

boundary_features = json.loads(boundary_file.read_text(encoding='utf-8-sig'))['features']
areas = {}
for feature in boundary_features:
    attrs = feature['properties']
    geometry = feature['geometry']
    number = int(attrs['area_numbe'])
    parts = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]
    areas[number] = {
        'name': attrs['community'],
        'parts': [[np.asarray(ring)[:, :2] for ring in part] for part in parts],
    }
assert len(areas) == 77, 'Expected the 77 official Chicago community areas.'

locations = (
    scored.select('longitude', 'latitude', 'failed').dropna(subset=['longitude', 'latitude']).toPandas()
)
xy = locations[['longitude', 'latitude']].to_numpy(dtype=float)
assigned = np.zeros(len(xy), dtype=int)
for area, values in sorted(areas.items()):
    for exterior, *holes in values['parts']:
        lower, upper = exterior.min(axis=0), exterior.max(axis=0)
        candidates = np.flatnonzero((assigned == 0) & ((xy >= lower) & (xy <= upper)).all(axis=1))
        if not len(candidates):
            continue
        points = xy[candidates]
        inside = PolygonPath(exterior, closed=True).contains_points(points, radius=1e-10)
        for hole in holes:
            inside &= ~PolygonPath(hole, closed=True).contains_points(points)
        assigned[candidates[inside]] = area

locations['area'] = assigned
mapped = locations[locations.area != 0].groupby('area').failed.agg(inspections='size', failures='sum')
community = (
    pd.DataFrame(
        {
            'area': sorted(areas),
            'community': [areas[i]['name'] for i in sorted(areas)],
        }
    )
    .join(mapped, on='area')
    .fillna({'inspections': 0, 'failures': 0})
)
community[['inspections', 'failures']] = community[['inspections', 'failures']].astype(int)
community['failure_rate'] = community.failures.div(community.inspections.replace(0, np.nan))
community['displayed'] = community.inspections >= MIN_MAP_VISITS
assert (
    community.inspections.sum() <= number_of_scored_inspections
    and community.failures.sum() <= number_of_failed_inspections
)
community.to_csv(era_output / 'community_area_rates.csv', index=False)
print(
    f'Matched {community.inspections.sum():,}/{number_of_scored_inspections:,} scored visits to polygons. '
    f'Unmatched or missing coordinates: {number_of_scored_inspections - community.inspections.sum():,}.'
)
display(
    community.loc[
        community.displayed,
        ['community', 'inspections', 'failures', 'failure_rate'],
    ]
    .nlargest(8, 'failure_rate')
    .round(4)
)


def draw_community_map(
    values,
    cmap,
    norm,
    legend,
    title,
    file,
    tick_marks=None,
    extend='neither',
):
    fig, ax = plt.subplots(figsize=(7.2, 7.5), layout='constrained')
    for area, details in sorted(areas.items()):
        value = values.get(area, np.nan)
        face = '#D7D9DC' if pd.isna(value) else cmap(norm(value))
        for rings in details['parts']:
            # Opposite ring directions preserve holes in Matplotlib's nonzero fill rule.
            paths = []
            for index, ring in enumerate(rings):
                area2 = np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])
                oriented = ring if (area2 > 0) == (index == 0) else ring[::-1]
                paths.append(PolygonPath(oriented, closed=True))
            patch = PathPatch(
                PolygonPath.make_compound_path(*paths),
                facecolor=face,
                edgecolor='white',
                linewidth=0.55,
            )
            ax.add_patch(patch)
    ax.autoscale_view()
    ax.set_aspect(1 / np.cos(np.deg2rad(41.85)))
    ax.set_axis_off()
    ax.set_title(title, loc='left', fontsize=12, pad=12)
    ax.text(
        0.01,
        -0.025,
        f'Grey indicates fewer than {MIN_MAP_VISITS} scored visits or unavailable rates.',
        transform=ax.transAxes,
        fontsize=9,
        color='#4a5965',
    )
    fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=norm),
        ax=ax,
        shrink=0.68,
        label=legend,
        ticks=tick_marks,
        extend=extend,
    )
    fig.savefig(file, dpi=170, bbox_inches='tight')
    plt.show()


bands = [0, 10, 15, 20, 25, 30, 35, 45]
palette = ListedColormap(plt.get_cmap('YlOrRd')(np.linspace(0.24, 0.96, len(bands) - 1)))
draw_community_map(
    (
        100 * community.set_index('area').failure_rate.where(community.set_index('area').displayed)
    ).to_dict(),
    palette,
    BoundaryNorm(bands, palette.N, clip=True),
    'Scored inspection failure rate (%)',
    f'{DISPLAY_ERA} · Failure by Chicago community area',
    era_output / 'community_area_map.png',
    bands,
    'max',
)


# ### Map inspection density and failure rates within the era
# 
# Plot visits per hexagon on a logarithmic color scale. Compare three chronological subperiods using the same geographic extent and rate scale. Require at least 20 visits in each displayed rate hexagon.

# In[ ]:


from matplotlib.colors import Normalize

point_window = (-87.95, -87.52, 41.64, 42.05)
points = (
    scored.select('longitude', 'latitude', 'failed', 'year')
    .filter(
        F.col('longitude').between(*point_window[:2]) & F.col('latitude').between(*point_window[2:])
    )
    .toPandas()
)
if ERA == 'before':
    time_blocks = [
        (2010, 2012, '2010–2012'),
        (2013, 2015, '2013–2015'),
        (2016, 2018, '2016–June 2018'),
    ]
else:
    time_blocks = [
        (2018, 2020, 'July 2018–2020'),
        (2021, 2023, '2021–2023'),
        (2024, 2026, '2024–10 Nov 2026'),
    ]
fig, axes = plt.subplots(1, 4, figsize=(13, 5), layout='constrained')
density = axes[0].hexbin(
    points.longitude,
    points.latitude,
    extent=point_window,
    gridsize=37,
    mincnt=1,
    bins='log',
    cmap='Blues',
)
fig.colorbar(density, ax=axes[0], label='Scored visits per hexagon', shrink=0.68)
axes[0].set_title('Inspection density\nAll eligible coordinates')
rate_scale = Normalize(0, 0.55)
for ax, (lower, upper, label) in zip(axes[1:], time_blocks):
    segment = points[points.year.between(lower, upper)]
    rates = ax.hexbin(
        segment.longitude,
        segment.latitude,
        C=segment.failed,
        extent=point_window,
        gridsize=37,
        reduce_C_function=np.mean,
        mincnt=20,
        norm=rate_scale,
        cmap='YlOrRd',
    )
    ax.set_title(f'{label}\n{len(segment):,} scored visits')
fig.colorbar(rates, ax=axes[1:], label='Failure share', shrink=0.68, extend='max')
for ax in axes:
    ax.set(xlim=point_window[:2], ylim=point_window[2:], aspect=1 / np.cos(np.deg2rad(41.85)))
    ax.set_axis_off()
fig.suptitle(
    f'{DISPLAY_ERA} · Locations and failure shares. Rate panels require 20 visits per hexagon.'
)
fig.savefig(era_output / 'inspection_density_and_hex_rates.png', dpi=160, bbox_inches='tight')
plt.show()


# ### Draw a chord diagram and animate the monthly trend
# 
# The chord diagram shows the strongest citation similarities among frequently cited items. Open the saved HTML file to replay the monthly failure trend in a browser.

# In[ ]:


# Open the saved HTML file to replay the monthly failure trend in a browser.
from matplotlib.path import Path as BezierPath
from matplotlib.patches import PathPatch, Wedge

fig, ax = plt.subplots(figsize=(6.3, 6.3), layout="constrained")
labels = sorted(item_position, key=lambda item: -item_counts[item])[:10]
positions = np.arange(len(labels)) * 2 * np.pi / len(labels)
palette = plt.get_cmap("tab10")
for i, (item, theta) in enumerate(zip(labels, positions)):
    degrees = np.rad2deg(theta)
    ax.add_patch(
        Wedge((0, 0), 1, degrees - 13, degrees + 13, width=0.12, facecolor=palette(i))
    )
    ax.text(
        1.13 * np.cos(theta),
        1.13 * np.sin(theta),
        str(item),
        ha="center",
        va="center",
        fontsize=10,
    )
pairs = sorted(
    (
        (similarity[item_position[a], item_position[b]], i, j)
        for i, a in enumerate(labels)
        for j, b in enumerate(labels)
        if i < j
    ),
    reverse=True,
)[:15]
for strength, i, j in sorted(pairs):
    endpoints = [(0.88 * np.cos(positions[k]), 0.88 * np.sin(positions[k])) for k in (i, j)]
    curve = BezierPath([endpoints[0], (0, 0), endpoints[1]], [1, 3, 3])
    ax.add_patch(
        PathPatch(
            curve,
            facecolor="none",
            edgecolor=palette(i),
            alpha=0.35,
            linewidth=1 + 6 * strength,
        )
    )
ax.set(
    xlim=(-1.27, 1.27),
    ylim=(-1.27, 1.27),
    aspect="equal",
    title=f"{DISPLAY_ERA} · Chord diagram of citation similarities",
)
ax.text(
    0,
    -1.23,
    "Chord width reflects cosine similarity. Labels are violation item codes.",
    ha="center",
    fontsize=8,
)
ax.axis("off")
fig.savefig(era_output / "citation_chord.png", dpi=160)
plt.show()

# An offline animation reveals the monthly line from left to right.
rate_by_month = monthly.failures.div(monthly.inspections.replace(0, np.nan)).to_numpy() * 100
values = rate_by_month[np.isfinite(rate_by_month)]
minimum, maximum = np.floor(values.min() / 5) * 5, np.ceil(values.max() / 5) * 5
if minimum == maximum:
    maximum += 5
x = np.linspace(52, 650, len(rate_by_month))
y = 140 - (rate_by_month - minimum) / (maximum - minimum) * 105
points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y) if np.isfinite(b))
first_month, last_month = monthly.year_month.iloc[[0, -1]]
clip = "failure-line-" + ERA
svg = f"""<svg viewBox="0 0 685 176" width="100%" role="img" aria-label="Animated monthly failure rate">
<defs><clipPath id="{clip}"><rect x="52" y="20" width="605" height="128">
<animate attributeName="width" from="0" to="605" dur="3s" fill="freeze" />
</rect></clipPath></defs><path d="M52 27V140H650" fill="none" stroke="#596979"/>
<polyline points="{points}" clip-path="url(#{clip})" stroke="#2D6183" stroke-width="2" fill="none"/>
<text x="48" y="39" text-anchor="end" font-size="11">{maximum:g}%</text>
<text x="48" y="143" text-anchor="end" font-size="11">{minimum:g}%</text>
<text x="52" y="161" font-size="11">{first_month}</text>
<text x="650" y="161" text-anchor="end" font-size="11">{last_month}</text></svg>"""
(era_output / "animated_monthly_failure.html").write_text(
    '<!doctype html><meta charset="utf-8"><title>Monthly failure rate</title>' + svg,
    encoding="utf-8",
)
display(HTML(svg))


# ## Chapter 10: Facility risk profiles and an improved classifier
# 
# This chapter adds two extensions to the assigned failure-rate analysis.
# 
# 1. **Facility risk profiles (K-means).** Each licensed facility is described once per calendar year by its facility type, the year, its community area (Chicago's equivalent of a borough), its count of failures in earlier years, its mix of inspection types and its mix of seasons. K-means groups these facility-years. WSS and the silhouette coefficient compare the number of clusters. Each cluster's own failure rate, which is not a clustering input, gives it a risk-level name.
# 2. **An improved classifier.** The Chapter 5 classifiers used facility type, risk, inspection type, month and two history fields. This version adds more information that is known before a visit: the previous result, days since the previous visit, the number of earlier failures and conditional passes, the number of violations at the previous visit, the community area and the season. The same time split, model settings and selection rules apply, so the test scores are directly comparable.

# ### Place every scored visit in a community area
# 
# The point-in-polygon test from the community-area map assigns each scored visit with coordinates to one of the 77 areas. Area 0 marks visits without usable coordinates. Both new sections reuse this table.

# In[ ]:


# Reuse the official polygons loaded for the community-area map.
visit_points = (
    scored.select('inspection_id', 'longitude', 'latitude')
    .dropna(subset=['longitude', 'latitude'])
    .toPandas()
)
point_xy = visit_points[['longitude', 'latitude']].to_numpy(dtype=float)
point_area = np.zeros(len(point_xy), dtype=int)
for area_number, details in sorted(areas.items()):
    for exterior, *holes in details['parts']:
        lower, upper = exterior.min(axis=0), exterior.max(axis=0)
        candidates_in_box = np.flatnonzero(
            (point_area == 0) & ((point_xy >= lower) & (point_xy <= upper)).all(axis=1)
        )
        if not len(candidates_in_box):
            continue
        points = point_xy[candidates_in_box]
        inside = PolygonPath(exterior, closed=True).contains_points(points, radius=1e-10)
        for hole in holes:
            inside &= ~PolygonPath(hole, closed=True).contains_points(points)
        point_area[candidates_in_box[inside]] = area_number
visit_points['area'] = point_area
visit_area = spark.createDataFrame(visit_points[['inspection_id', 'area']])
scored_area = (
    scored.join(visit_area, 'inspection_id', 'left')
    .fillna(0, ['area'])
    .withColumn(
        'season',
        F.when(F.col('month').isin(12, 1, 2), 'Winter')
        .when(F.col('month').isin(3, 4, 5), 'Spring')
        .when(F.col('month').isin(6, 7, 8), 'Summer')
        .otherwise('Autumn'),
    )
    .cache()
)
area_matched = scored_area.filter(F.col('area') > 0).count()
assert scored_area.count() == number_of_scored_inspections
print(
    f'Visits placed in a community area: {area_matched:,} of {number_of_scored_inspections:,} '
    f'({area_matched / number_of_scored_inspections:.1%}).'
)


# ### Cluster facility-years into risk profiles with K-means
# 
# One row describes one licence in one calendar year. Its features are:
# 
# - **Facility type**: restaurant, grocery store, school or children's service, or other (four indicator columns).
# - **Year** of the visits.
# - **Community area**: the failure rate of the facility's area, computed from all other facilities in that area so a facility's own visits do not describe its neighbourhood.
# - **Historical failure count**: failures at the same licence in earlier years, on a log scale.
# - **Inspection type**: the shares of the year's visits that were canvass, complaint, licence and re-inspection visits.
# - **Season**: the shares of the year's visits in winter, spring, summer and autumn.
# 
# The features are standardised so each has mean 0 and standard deviation 1. K-means runs for k = 2 to 8. WSS (within-cluster sum of squares) falls as k grows; the silhouette coefficient, from −1 to 1, measures how well separated the clusters are. The notebook keeps the k between 3 and 6 with the highest silhouette, so that at least three risk levels can be named, and skips any k that leaves a cluster with fewer than 1% of the facility-years, because a handful of unusual rows cannot describe a risk level. The year's failure rate is **not** a clustering input. It is used afterwards to measure each cluster's risk and to name it.

# In[ ]:


from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler as FeatureScaler, VectorAssembler as FeatureAssembler

facility_group = (
    F.when(F.col('facility').contains('RESTAURANT'), 'Restaurant')
    .when(F.col('facility').contains('GROCERY'), 'Grocery store')
    .when(
        F.col('facility').rlike('SCHOOL|CHILDREN|DAYCARE|DAY CARE'),
        'School or children',
    )
    .otherwise('Other')
)
visit_kind = (
    scored_area.filter(F.col('licence') > 0)
    .withColumn('facility_group', facility_group)
    .withColumn('type_upper', F.upper(F.col('inspection_type')))
    .withColumn('reinspection', F.col('type_upper').rlike('RE-?INSP').cast('int'))
    .withColumn(
        'kind',
        F.when(F.col('type_upper').contains('COMPLAINT'), 'complaint')
        .when(F.col('type_upper').contains('LICENSE'), 'license')
        .when(F.col('type_upper').contains('CANVASS'), 'canvass')
        .otherwise('other_type'),
    )
)
by_year = Window.partitionBy('licence', 'year')
facility_year = (
    visit_kind.groupBy('licence', 'year')
    .agg(
        F.count('*').alias('visits'),
        F.sum('failed').alias('failures'),
        F.mode('facility_group').alias('facility_group'),
        F.mode('area').alias('area'),
        *[
            F.avg((F.col('kind') == k).cast('int')).alias(f'{k}_share')
            for k in ('canvass', 'complaint', 'license')
        ],
        F.avg('reinspection').alias('reinspection_share'),
        *[
            F.avg((F.col('season') == s).cast('int')).alias(f'{s.lower()}_share')
            for s in ('Winter', 'Spring', 'Summer', 'Autumn')
        ],
    )
)
earlier_years = (
    Window.partitionBy('licence').orderBy('year').rowsBetween(Window.unboundedPreceding, -1)
)
area_totals = facility_year.groupBy('area').agg(
    F.sum('visits').alias('area_visits'), F.sum('failures').alias('area_failures')
)
citywide_rate = number_of_failed_inspections / number_of_scored_inspections
facility_year = (
    facility_year.withColumn(
        'prior_failures', F.coalesce(F.sum('failures').over(earlier_years), F.lit(0))
    )
    .join(area_totals, 'area', 'left')
    .withColumn(
        'area_rate',
        F.when(
            (F.col('area') > 0) & (F.col('area_visits') - F.col('visits') >= 30),
            (F.col('area_failures') - F.col('failures'))
            / (F.col('area_visits') - F.col('visits')),
        ).otherwise(F.lit(citywide_rate)),
    )
    .withColumn('log_prior_failures', F.log1p('prior_failures'))
    .withColumn('failure_rate', F.col('failures') / F.col('visits'))
    .withColumn('year_index', (F.col('year') - F.lit(int(scored.agg(F.min('year')).first()[0]))).cast('double'))
)
for group in ('Restaurant', 'Grocery store', 'School or children', 'Other'):
    facility_year = facility_year.withColumn(
        'is_' + group.lower().replace(' ', '_'), (F.col('facility_group') == group).cast('double')
    )
risk_features = [
    'is_restaurant', 'is_grocery_store', 'is_school_or_children', 'is_other',
    'year_index', 'area_rate', 'log_prior_failures',
    'canvass_share', 'complaint_share', 'license_share', 'reinspection_share',
    'winter_share', 'spring_share', 'summer_share', 'autumn_share',
]
risk_vectors = FeatureAssembler(inputCols=risk_features, outputCol='risk_raw').transform(facility_year)
risk_scaler = FeatureScaler(inputCol='risk_raw', outputCol='risk_scaled', withMean=True, withStd=True).fit(risk_vectors)
# One partition in a fixed order makes the K-means start, and so the clusters, repeat exactly on every run.
risk_data = risk_scaler.transform(risk_vectors).repartition(1).sortWithinPartitions('licence', 'year').cache()
facility_years = risk_data.count()

silhouette_evaluator = ClusteringEvaluator(
    featuresCol='risk_scaled', predictionCol='prediction', metricName='silhouette',
    distanceMeasure='squaredEuclidean',
)
risk_runs, risk_models = [], {}
for k in range(2, 9):
    model = KMeans(k=k, seed=SEED, initMode='k-means||', maxIter=40, featuresCol='risk_scaled').fit(risk_data)
    risk_runs.append(
        {
            'k': k,
            'wss': model.summary.trainingCost,
            'silhouette': silhouette_evaluator.evaluate(model.transform(risk_data)),
            'smallest_cluster_share': min(model.summary.clusterSizes) / facility_years,
        }
    )
    risk_models[k] = model
risk_search = pd.DataFrame(risk_runs)
usable = risk_search[risk_search.k.between(3, 6) & (risk_search.smallest_cluster_share >= 0.01)]
if usable.empty:
    usable = risk_search[risk_search.k.between(3, 6)]
risk_k = int(usable.sort_values('silhouette', ascending=False).k.iloc[0])
risk_search['chosen'] = risk_search.k == risk_k
risk_search.to_csv(era_output / 'facility_risk_k_search.csv', index=False)
print(f'Facility-years clustered: {facility_years:,} | chosen k = {risk_k} '
      '(best silhouette for k = 3 to 6 with every cluster holding at least 1% of facility-years)')
display(risk_search.round(4))

risk_model = risk_models[risk_k]
assigned_risk = risk_model.transform(risk_data).withColumnRenamed('prediction', 'cluster').cache()
risk_profiles = (
    assigned_risk.groupBy('cluster')
    .agg(
        F.count('*').alias('facility_years'),
        F.sum('visits').alias('visits'),
        F.sum('failures').alias('failures'),
        *[F.avg(c).alias(c) for c in risk_features if c != 'year_index'],
        F.avg('prior_failures').alias('mean_prior_failures'),
        F.avg('year').alias('mean_year'),
    )
    .toPandas()
)
risk_profiles['failure_rate'] = risk_profiles.failures / risk_profiles.visits
risk_profiles = risk_profiles.sort_values('failure_rate').reset_index(drop=True)
level_names = {
    3: ['Low risk', 'Medium risk', 'High risk'],
    4: ['Low risk', 'Medium risk', 'High risk', 'Very high risk'],
    5: ['Very low risk', 'Low risk', 'Medium risk', 'High risk', 'Very high risk'],
    6: ['Very low risk', 'Low risk', 'Medium risk', 'Elevated risk', 'High risk', 'Very high risk'],
}[risk_k]
risk_profiles['risk_level'] = level_names
describe = {
    'is_restaurant': 'restaurants', 'is_grocery_store': 'grocery stores',
    'is_school_or_children': 'schools/children', 'is_other': 'other facility types',
    'area_rate': 'high-failure areas', 'log_prior_failures': 'many earlier failures',
    'complaint_share': 'complaint visits', 'license_share': 'licence visits',
    'canvass_share': 'routine canvass visits', 'reinspection_share': 're-inspections',
    'winter_share': 'winter visits', 'spring_share': 'spring visits',
    'summer_share': 'summer visits', 'autumn_share': 'autumn visits',
}
centres = pd.DataFrame(risk_model.clusterCenters(), columns=risk_features)
risk_profiles['profile'] = [
    ', '.join(
        describe[c] for c in centres.loc[cluster].drop('year_index').sort_values(ascending=False).index[:2]
    )
    for cluster in risk_profiles.cluster
]
risk_profiles['share_of_facility_years'] = risk_profiles.facility_years / facility_years
assert risk_profiles.visits.sum() == assigned_risk.agg(F.sum('visits')).first()[0]
risk_profiles.to_csv(era_output / 'facility_risk_profiles.csv', index=False)
display(
    risk_profiles[
        ['risk_level', 'cluster', 'facility_years', 'visits', 'failures', 'failure_rate',
         'mean_prior_failures', 'complaint_share', 'area_rate', 'profile']
    ].round(4)
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout='constrained')
axes[0].plot(risk_search.k, risk_search.wss, 'o-', color='#2f6690')
axes[0].axvline(risk_k, linestyle='--', color='grey')
axes[0].set(xlabel='Number of clusters (k)', ylabel='WSS', title='Elbow: within-cluster sum of squares')
axes[1].plot(risk_search.k, risk_search.silhouette, 'o-', color='#c0392b')
axes[1].axvline(risk_k, linestyle='--', color='grey')
axes[1].set(xlabel='Number of clusters (k)', ylabel='Silhouette coefficient', title='Silhouette by k')
colours = plt.get_cmap('YlOrRd')(np.linspace(0.25, 0.95, risk_k))
bars = axes[2].barh(risk_profiles.risk_level, 100 * risk_profiles.failure_rate, color=colours)
axes[2].axvline(100 * citywide_rate, linestyle=':', color='grey', label='Period failure rate')
for bar, n in zip(bars, risk_profiles.facility_years):
    axes[2].text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f'{n:,} facility-years', va='center', fontsize=8)
axes[2].set(xlabel='Failure rate inside the cluster (%)', title=f'Risk levels at k = {risk_k}')
axes[2].legend(fontsize=8, loc='lower right')
fig.suptitle(f'{DISPLAY_ERA} · Facility risk profiles from K-means')
fig.savefig(era_output / 'facility_risk_profiles.png', dpi=160, bbox_inches='tight')
plt.show()

top_levels = level_names[-2:]
level_of_cluster = dict(zip(risk_profiles.cluster, risk_profiles.risk_level))
area_risk = (
    assigned_risk.filter(F.col('area') > 0)
    .select('area', 'cluster')
    .toPandas()
    .assign(risk_level=lambda d: d.cluster.map(level_of_cluster))
    .groupby('area')
    .agg(facility_years=('cluster', 'size'), high_risk=('risk_level', lambda s: s.isin(top_levels).sum()))
)
area_risk['high_risk_share'] = area_risk.high_risk / area_risk.facility_years
area_risk = area_risk.join(pd.Series({a: d['name'] for a, d in areas.items()}, name='community'))
area_risk.to_csv(era_output / 'facility_risk_by_area.csv')
share_bands = [0, 10, 20, 30, 40, 50, 70]
share_palette = ListedColormap(plt.get_cmap('PuRd')(np.linspace(0.2, 0.95, len(share_bands) - 1)))
draw_community_map(
    (100 * area_risk.high_risk_share.where(
        community.set_index('area').displayed.reindex(area_risk.index, fill_value=False)
    )).to_dict(),
    share_palette,
    BoundaryNorm(share_bands, share_palette.N, clip=True),
    f'Facility-years in the two highest risk levels (%)',
    f'{DISPLAY_ERA} · Where high-risk facility profiles are',
    era_output / 'facility_risk_map.png',
    share_bands,
    'max',
)
risk_data.unpersist()
assigned_risk.unpersist()


# ### Improve the classifiers with more pre-visit history
# 
# Every new feature is known before the visit starts:
# 
# - **Previous result** of the same licence (Pass, Pass with Conditions, Fail, or no earlier visit).
# - **Days since the previous visit** (log scale) and an indicator for any earlier visit.
# - **Earlier failures** (log count) and the **share of earlier conditional passes**.
# - **Violations recorded at the previous visit** (log count). Today's violations stay excluded.
# - **Community area** and **season** as categories.
# 
# The training, validation and test dates, the model settings, the selection by validation average precision and the F1 threshold are the same as in Chapter 5. One extra gradient-boosted setting with 60 trees is added to the candidates. Accuracy is shown beside the accuracy of predicting that every visit passes, because about four in five visits do not fail. Precision in the top 10% of scores shows how many of the visits an inspector would check first actually fail.
# 
# We retrain the six classifiers on the same splits, first with the original inputs and then with the added visit history, so the two versions can be compared directly. The original-input scores match Chapter 5.

# In[ ]:


from pyspark.ml.feature import OneHotEncoder as Encoder2, StandardScaler as Scaler2, StringIndexer as Indexer2, VectorAssembler as Assembler2
from sklearn.metrics import accuracy_score

# Free Spark memory held by earlier chapters. Anything dropped here is recomputed if a later cell needs it.
spark.catalog.clearCache()
scored = scored.cache()
scored_area = scored_area.cache()

violation_items = F.when(
    F.col('violations').isNull() | (F.length(F.trim(F.col('violations'))) == 0), F.lit(0)
).otherwise(F.size(F.split(F.col('violations'), r'\|')))
daily_detail = (
    scored_area.filter(F.col('licence') > 0)
    .withColumn('violation_items', violation_items)
    .groupBy('licence', 'date')
    .agg(
        F.count('*').alias('daily_count'),
        F.sum('failed').alias('daily_failed'),
        F.sum((F.col('outcome') == 'Pass w/ Conditions').cast('int')).alias('daily_conditional'),
        F.sum('violation_items').alias('daily_violations'),
    )
)
by_licence = Window.partitionBy('licence').orderBy('date')
history_more = daily_detail.select(
    'licence',
    'date',
    F.coalesce(F.sum('daily_count').over(earlier), F.lit(0)).alias('prior_count'),
    F.coalesce(F.sum('daily_failed').over(earlier), F.lit(0)).alias('prior_failed'),
    F.coalesce(F.sum('daily_conditional').over(earlier), F.lit(0)).alias('prior_conditional'),
    F.lag('date').over(by_licence).alias('previous_date'),
    F.lag('daily_failed').over(by_licence).alias('previous_failed'),
    F.lag('daily_conditional').over(by_licence).alias('previous_conditional'),
    F.lag('daily_violations').over(by_licence).alias('previous_violations'),
)
features_more = (
    scored_area.select('licence', 'date', 'facility', 'risk', 'inspection_type', 'month', 'season', 'area', 'failed')
    .join(history_more, ['licence', 'date'], 'left')
    .fillna(0, ['prior_count', 'prior_failed', 'prior_conditional'])
    .withColumn(
        'previous_result',
        F.when(F.col('previous_date').isNull(), 'No earlier visit')
        .when(F.col('previous_failed') > 0, 'Fail')
        .when(F.col('previous_conditional') > 0, 'Pass w/ Conditions')
        .otherwise('Pass'),
    )
    .withColumn('has_history', (F.col('prior_count') > 0).cast('double'))
    .withColumn('log_days_since', F.log1p(F.coalesce(F.datediff('date', 'previous_date'), F.lit(0))))
    .withColumn('log_previous_violations', F.log1p(F.coalesce('previous_violations', F.lit(0))))
    .withColumn('log_prior_count', F.log1p('prior_count'))
    .withColumn('log_prior_failed', F.log1p('prior_failed'))
    .withColumn('prior_rate', F.when(F.col('prior_count') > 0, F.col('prior_failed') / F.col('prior_count')).otherwise(0.0))
    .withColumn(
        'prior_conditional_rate',
        F.when(F.col('prior_count') > 0, F.col('prior_conditional') / F.col('prior_count')).otherwise(0.0),
    )
    .withColumn('area_name', F.col('area').cast('string'))
    .withColumn('label', F.col('failed').cast('double'))
    .cache()
)
assert features_more.count() == number_of_scored_inspections
training_more = features_more.filter(F.col('date') < VALIDATION_START)
validation_more = features_more.filter((F.col('date') >= VALIDATION_START) & (F.col('date') < TEST_START))
test_more = features_more.filter(F.col('date') >= TEST_START)
categories_more = ['facility', 'risk', 'inspection_type', 'previous_result', 'area_name', 'season']
numeric_more = [
    'month', 'log_prior_count', 'prior_rate', 'log_prior_failed', 'prior_conditional_rate',
    'log_days_since', 'log_previous_violations', 'has_history',
]
preprocess_more = Pipeline(
    stages=[
        *[Indexer2(inputCol=c, outputCol=c + '_index', handleInvalid='keep') for c in categories_more],
        Encoder2(
            inputCols=[c + '_index' for c in categories_more],
            outputCols=[c + '_vector' for c in categories_more],
            handleInvalid='keep',
        ),
        Assembler2(inputCols=[c + '_vector' for c in categories_more] + numeric_more, outputCol='features'),
        Scaler2(inputCol='features', outputCol='scaled_features', withMean=False, withStd=True),
    ]
).fit(training_more)
fit_more, validation_data_more, test_data_more = [
    preprocess_more.transform(block).select('label', 'features', 'scaled_features').cache()
    for block in (training_more, validation_more, test_more)
]
sizes_more = [block.count() for block in (fit_more, validation_data_more, test_data_more)]
assert sizes_more == split_sizes, 'The improved features must use exactly the same visits as Chapter 5.'
input_size_more = int(fit_more.schema['scaled_features'].metadata['ml_attr']['num_attrs'])
print('Train / validation / test:', sizes_more, '| features per visit:', input_size_more, 'instead of',
      int(fit_data.schema['scaled_features'].metadata['ml_attr']['num_attrs']))

candidates_more = {
    'Logistic Regression': [
        (f'L2={reg:g}', LogisticRegression(featuresCol='scaled_features', maxIter=40, regParam=reg, elasticNetParam=0.0))
        for reg in (0.0, 0.01, 0.1, 1.0)
    ],
    'Decision Tree': [(f'depth={d}', DecisionTreeClassifier(maxDepth=d, seed=SEED)) for d in (5, 10)],
    'Random Forest': [('50 trees, depth=8', RandomForestClassifier(numTrees=50, maxDepth=8, seed=SEED))],
    'GBT': [
        ('20 iterations, depth=5', GBTClassifier(maxIter=20, maxDepth=5, seed=SEED)),
        ('60 iterations, depth=5', GBTClassifier(maxIter=60, maxDepth=5, stepSize=0.1, seed=SEED)),
    ],
}
if RUN_EXTRA_CLASSIFIERS:
    candidates_more['Linear SVM'] = [('L2=0.1', LinearSVC(featuresCol='scaled_features', maxIter=25, regParam=0.1))]
    candidates_more['Neural Network'] = [
        ('8 hidden units', MultilayerPerceptronClassifier(
            featuresCol='scaled_features', layers=[input_size_more, 8, 2], maxIter=30, seed=SEED))
    ]

fitted_more = {}
for name, settings in candidates_more.items():
    best = None
    for setting, estimator in settings:
        model = estimator.fit(fit_more)
        margin = name == 'Linear SVM'
        labels, scores = prediction_arrays(model, validation_data_more, margin)
        validation_ap = average_precision_score(labels, scores)
        if best is None or validation_ap > best['validation_ap']:
            threshold, validation_f1 = f1_cutoff(labels, scores)
            best = {'setting': setting, 'model_object': model, 'margin': margin,
                    'validation_ap': validation_ap, 'threshold': threshold}
    fitted_more[name] = best


def scoreboard(labels, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    top = np.argsort(-scores)[: max(1, int(round(0.10 * len(scores))))]
    return {
        'test_ap': average_precision_score(labels, scores),
        'test_auc': roc_auc_score(labels, scores),
        'test_accuracy': accuracy_score(labels, predictions),
        'test_precision': precision_score(labels, predictions, zero_division=0),
        'test_recall': recall_score(labels, predictions, zero_division=0),
        'test_f1': f1_score(labels, predictions, zero_division=0),
        'precision_top_10pct': labels[top].mean(),
    }


comparison_rows = []
for name, choice in fitted_more.items():
    labels, scores = prediction_arrays(choice['model_object'], test_data_more, choice['margin'])
    improved = scoreboard(labels, scores, choice['threshold'])
    base_labels, base_scores = test_curves[name]
    baseline = scoreboard(base_labels, base_scores, fitted[name]['threshold'])
    for version, values, setting in (('Original inputs', baseline, fitted[name]['setting']),
                                     ('With visit history', improved, choice['setting'])):
        comparison_rows.append({'model': name, 'version': version, 'setting': setting,
                                'test_n': len(labels), 'always_pass_accuracy': 1 - labels.mean(), **values})
improved_comparison = pd.DataFrame(comparison_rows)
improved_comparison.to_csv(era_output / 'improved_model_comparison.csv', index=False)
wide = improved_comparison.pivot(index='model', columns='version',
                                 values=['test_ap', 'test_auc', 'test_accuracy', 'test_precision', 'precision_top_10pct'])
wide = wide.sort_values(('test_ap', 'With visit history'), ascending=False)
best_improved = wide.index[0]
print('Best improved model by test AP:', best_improved)
display(wide.round(4))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout='constrained')
order = list(wide.index)
x = np.arange(len(order))
for ax, metric, title in zip(
    axes,
    ['test_ap', 'test_precision', 'precision_top_10pct'],
    ['Test average precision', 'Test precision at the F1 threshold', 'Precision in the top 10% of scores'],
):
    before_values = wide[(metric, 'Original inputs')].reindex(order)
    after_values = wide[(metric, 'With visit history')].reindex(order)
    ax.bar(x - 0.2, before_values, 0.4, label='Original inputs', color='#9fb4c7')
    ax.bar(x + 0.2, after_values, 0.4, label='With visit history', color='#2f6690')
    ax.set_xticks(x, order, rotation=30, ha='right', fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(after_values.max(), before_values.max()) * 1.18)
axes[0].axhline(1 - improved_comparison.always_pass_accuracy.iloc[0], linestyle=':', color='grey', label='Failure share')
axes[0].legend(fontsize=8)
fig.suptitle(f'{DISPLAY_ERA} · Same test visits, more pre-visit history')
fig.savefig(era_output / 'improved_model_comparison.png', dpi=160, bbox_inches='tight')
plt.show()

gbt_more = fitted_more['GBT']['model_object']
attributes = fit_more.schema['features'].metadata['ml_attr']['attrs']
names_by_index = {a['idx']: a['name'] for kind in attributes.values() for a in kind}
importance = pd.Series(gbt_more.featureImportances.toArray(),
                       index=[names_by_index.get(i, str(i)) for i in range(input_size_more)])
group_of = lambda n: next((c for c in categories_more if n.startswith(c + '_vector')), n)
grouped_importance = importance.groupby(importance.index.map(group_of)).sum().sort_values(ascending=False)
grouped_importance.rename('gbt_split_importance').to_csv(era_output / 'improved_gbt_feature_importance.csv')
display(grouped_importance.round(4).to_frame('GBT split importance'))


# ## Save this era's results
# 
# The period summary contains aggregate counts, scores and cluster sizes. The post-policy notebook reads both period summaries from the shared results folder. Inspection IDs and licence-level predictions are excluded from the comparison bundle.

# ### Write the aggregate results for this period
# 
# Export the outcome counts, models, clusters and recommendation scores. The post-policy notebook reads the pre-policy summary from this results folder.

# In[ ]:


# The other period reads these aggregate results from disk.
match_start, match_end = MATCHED[ERA]
near = scored.filter((F.col('date') >= match_start) & (F.col('date') < match_end))
near_groups = (
    near.groupBy('facility')
    .agg(F.count('*').alias('inspections'), F.sum('failed').alias('failures'))
    .toPandas()
)
near_outcome = near.groupBy('outcome').count().toPandas().set_index('outcome')['count']
mix = outcome_mix.set_index('outcome')['count']
period_types = (
    counts_by_facility_and_year.groupby('facility')[['inspections', 'failures']]
    .sum()
    .reset_index()
)
inspection_mix = (
    scored.groupBy('inspection_type')
    .agg(F.count('*').alias('inspections'), F.sum('failed').alias('failures'))
    .toPandas()
)


def records(frame):
    return json.loads(frame.to_json(orient='records', double_precision=12))


summary = {
    'era': ERA,
    'policy_date': CHANGE,
    'source_file': period_csv_file.name,
    'observed_start': str(start),
    'observed_end': str(end),
    'era_rows': int(total),
    'scored': number_of_scored_inspections,
    'failures': number_of_failed_inspections,
    'outcomes': {s: int(mix.get(s, 0)) for s in SCORED},
    'matched_start': match_start,
    'matched_end_exclusive': match_end,
    'matched_outcomes': {s: int(near_outcome.get(s, 0)) for s in SCORED},
    'matched_facilities': records(near_groups),
    'facility_totals': records(period_types),
    'inspection_types': records(inspection_mix),
    'annual': records(yearly),
    'classifier_results': records(model_results),
    'validation_winner': winner,
    'cluster_count': chosen_k,
    'cluster_costs': records(cluster_search),
    'pca_variance': explained,
    'recommendation': records(recommender_results),
    'training_item_codes': int(train_pairs.item.nunique()),
    'replay_check': native_status,
    'community_scored': int(community.inspections.sum()),
    'minimum_map_visits': int(MIN_MAP_VISITS),
    'classifier_examples_sample': records(optional_classification),
    'monthly_volume_regression': records(volume_metrics),
}
summary_path = era_output / 'summary.json'
summary_path.write_text(
    json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8'
)
print(
    f'{DISPLAY_ERA}: {number_of_failed_inspections:,}/{number_of_scored_inspections:,} failed ({rate:.2%}).'
)
print(f'Chosen classifier: {winner}; test AP = {model_results.iloc[0].test_ap:.3f}.')
print('Saved comparison bundle:', summary_path)


# ## Final comparison: What changed around 1 July 2018?
# 
# The full-period comparison shows the overall change. A sensitivity check aligns 24 months on either side of the exact policy date (July 2016–June 2018 vs July 2018–June 2020). A second check standardizes the matched-window rates to a common pooled mix of facility types with at least 100 scored visits in each window. Shared-type coverage is reported for both windows. These are observational comparisons. Changes in inspection mix, scheduling, seasonality or other events, including the beginning of the pandemic in the later matched window, can also affect results. Violation codes and learned cluster labels are era-specific.

# ### Compare the full periods and aligned windows
# 
# Read the outcome changes in percentage points, with the counts beside them. Compare the full periods with one- and two-year windows and a common facility mix. The comparison describes observed differences around the policy date.

# In[ ]:


pre_path = output / 'before' / 'summary.json'
if not pre_path.is_file():
    print(
        'Run the pre-policy notebook with this same OUTPUT_DIR and rerun this cell to compare the two eras.'
    )
else:
    pre = json.loads(pre_path.read_text(encoding='utf8'))
    post = summary
    if (
        pre.get('era') != 'before'
        or pre.get('policy_date') != CHANGE
        or pre['observed_end'] >= CHANGE
    ):
        raise ValueError(
            'The pre-policy comparison bundle has incompatible scope.'
        )

    def outcome_comparison(outcome_key):
        table = pd.DataFrame(
            {
                DISPLAY_ERA: post[outcome_key],
                'Before 1 July 2018': pre[outcome_key],
            }
        )
        table = table[['Before 1 July 2018', DISPLAY_ERA]].reindex(SCORED)
        rates = table.div(table.sum(axis=0), axis=1)
        return table, rates, 100 * (rates.iloc[:, 1] - rates.iloc[:, 0])

    full_counts, full_rates, full_change = outcome_comparison('outcomes')
    near_counts, near_rates, near_change = outcome_comparison(
        'matched_outcomes'
    )
    if (near_counts.sum() == 0).any():
        raise ValueError(
            'The comparison needs inspections in both matched windows.'
        )
    display(
        pd.concat(
            [
                full_counts.add_prefix('Full count · '),
                full_rates.mul(100).add_prefix('Full % · '),
                full_change.rename('Full change (pp)'),
                near_counts.add_prefix('Matched count · '),
                near_rates.mul(100).add_prefix('Matched % · '),
                near_change.rename('Matched change (pp)'),
            ],
            axis=1,
        ).round(2)
    )
    chi2, pvalue, dof, _ = chi2_contingency(full_counts.T)
    print(
        f'Full outcome mix: Pearson chi-square = {chi2:,.1f}, df = {dof}, p {"< 0.001" if pvalue < .001 else f"= {pvalue:.3g}"}.'
    )
    print(
        'Visit-level test assumes independent inspections; the observed effect sizes above are the main comparison.'
    )

    def shared_rates(key):
        before_types = pd.DataFrame(pre[key])
        after_types = pd.DataFrame(post[key])
        shared = before_types.merge(
            after_types, on='facility', suffixes=('_pre', '_post')
        )
        shared = shared[
            (shared.inspections_pre >= 100) & (shared.inspections_post >= 100)
        ].copy()
        shared['pre_rate'] = shared.failures_pre / shared.inspections_pre
        shared['post_rate'] = shared.failures_post / shared.inspections_post
        shared['change_pp'] = 100 * (shared.post_rate - shared.pre_rate)
        shared['combined_n'] = shared.inspections_pre + shared.inspections_post
        return shared.sort_values('combined_n', ascending=False)

    matched_types = shared_rates('matched_facilities')
    full_types = shared_rates('facility_totals')
    if not matched_types.empty:
        weights = matched_types.combined_n / matched_types.combined_n.sum()
        standardized = float((weights * matched_types.change_pp).sum())
        coverage_pre = (
            matched_types.inspections_pre.sum() / near_counts.iloc[:, 0].sum()
        )
        coverage_post = (
            matched_types.inspections_post.sum() / near_counts.iloc[:, 1].sum()
        )
        print(
            f'Matched, common-mix change: {standardized:+.2f} pp across {len(matched_types)} facility types.'
        )
        print(
            f'Shared-type scored coverage: {coverage_pre:.1%} pre, {coverage_post:.1%} post.'
        )
    else:
        standardized = None
        print(
            'No facility type met the 100-visit threshold in both matched windows.'
        )
    display(
        full_types[
            [
                'facility',
                'inspections_pre',
                'pre_rate',
                'inspections_post',
                'post_rate',
                'change_pp',
            ]
        ]
        .head(12)
        .round(4)
    )
    full_types.to_csv(output / 'comparison_facility_types.csv', index=False)
    matched_types.to_csv(
        output / 'comparison_matched_facility_types.csv', index=False
    )

    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for results, color in [(pre, COLORS['before']), (post, COLORS['after'])]:
        trend = pd.DataFrame(results['annual'])
        ax.plot(
            trend.year,
            100 * trend.rate,
            marker='o',
            color=color,
            label=(
                'Before 1 July 2018'
                if results['era'] == 'before'
                else 'From 1 July 2018'
            ),
        )
    ax.set(
        title='Failure rate by year and inspection procedure',
        xlabel='Year (2018 shown separately for January–June and July–December; 2026 partial)',
        ylabel='Failure rate (%)',
    )
    ax.legend()
    fig.savefig(
        output / 'policy_failure_trend.png', dpi=160, bbox_inches='tight'
    )
    plt.show()

    pre_metrics = pd.DataFrame(pre['classifier_results'])
    post_metrics = pd.DataFrame(post['classifier_results'])
    metrics = [
        'model',
        'test_n',
        'test_base_rate',
        'test_auc',
        'test_ap',
        'test_f1',
    ]
    model_comparison = pre_metrics[metrics].merge(
        post_metrics[metrics], on='model', suffixes=('_pre', '_post')
    )
    display(model_comparison.round(4))
    print(
        'This table uses models trained and tested within their own eras. The next section checks cross-era transfer on common held-out cohorts.'
    )
    compare_recs = pd.DataFrame(pre['recommendation']).merge(
        pd.DataFrame(post['recommendation']),
        on=['method', 'cohort'],
        suffixes=('_pre', '_post'),
    )
    display(compare_recs.round(4))
    print(
        f'PCA explained variance in two components: {sum(pre["pca_variance"]):.1%} pre, {sum(post["pca_variance"]):.1%} post.'
    )
    print(
        f'Observed full-window failure change: {full_change["Fail"]:+.2f} pp; matched window: {near_change["Fail"]:+.2f} pp.'
    )
    print(
        f'Observed full-window conditional-pass change: {full_change["Pass w/ Conditions"]:+.2f} pp.'
    )
    comparison = {
        'overall_outcome_change_pp': full_change.to_dict(),
        'matched_outcome_change_pp': near_change.to_dict(),
        'matched_facility_standardized_change_pp': standardized,
        'classification': records(model_comparison),
        'recommenders': records(compare_recs),
    }
    (output / 'comparison.json').write_text(
        json.dumps(comparison, indent=2, allow_nan=False), encoding='utf8'
    )

    # Check one year on each side of the change, before the pandemic.
    comparison_months = []
    for name, start_month, end_month in [
        ('before', '2017-07', '2018-07'),
        ('after', '2018-07', '2019-07'),
    ]:
        aligned = pd.read_csv(
            output / name / 'monthly_counts.csv', dtype={'year_month': str}
        )
        selection = aligned[
            aligned.year_month.ge(start_month)
            & aligned.year_month.lt(end_month)
        ]
        assert len(selection) == 12
        comparison_months.append(
            (int(selection.inspections.sum()), int(selection.failures.sum()))
        )
    (pre_n, pre_f), (post_n, post_f) = comparison_months
    one_year_change = 100 * (post_f / post_n - pre_f / pre_n)
    comparison['aligned_12_months'] = {
        'pre_scored': pre_n,
        'pre_failures': pre_f,
        'post_scored': post_n,
        'post_failures': post_f,
        'failure_rate_change_pp': one_year_change,
    }
    (output / 'comparison.json').write_text(
        json.dumps(comparison, indent=2, allow_nan=False), encoding='utf8'
    )
    print(
        f'Before the pandemic | July 2017 to June 2018: {pre_f:,}/{pre_n:,} ({pre_f/pre_n:.2%}).'
    )
    print(
        f'July 2018 to June 2019: {post_f:,}/{post_n:,} ({post_f/post_n:.2%}); change {one_year_change:+.2f} pp.'
    )
    fig, ax = plt.subplots(figsize=(9, 3.9), layout='constrained')
    panels = pd.concat([full_rates, near_rates], axis=1)
    panel_names = [
        'Full · pre',
        'Full · post',
        '24 months · pre',
        '24 months · post',
    ]
    bottom = np.zeros(len(panel_names))
    for status in SCORED:
        height = 100 * panels.loc[status].to_numpy()
        ax.bar(
            panel_names,
            height,
            bottom=bottom,
            color=COLORS[status],
            label=status,
        )
        for i, (lo, h) in enumerate(zip(bottom, height)):
            if h >= 8:
                ax.text(
                    i,
                    lo + h / 2,
                    f'{h:.1f}%',
                    ha='center',
                    va='center',
                    color='white',
                    fontweight='bold',
                )
        bottom += height
    ax.set(
        ylabel='Share of scored inspections (%)',
        title='Outcome mix around the July 2018 procedure change',
        ylim=(0, 100),
    )
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=3)
    fig.savefig(
        output / 'policy_outcome_mix.png', dpi=160, bbox_inches='tight'
    )
    plt.show()


# ### Test both fitted Spark models on both held-out periods
# 
# This 2×2 test uses identical held-out rows for each pair of models within a test period. It applies each model’s original encoder and frozen threshold. The main comparisons are the two scores within each column. Previously unseen categories follow the fitted encoder’s unknown-category rule.

# In[ ]:


# This 2×2 test uses identical held-out rows for each pair of models within a test period.
era_keys = ('before', 'after')
required_transfer = [
    output / era / name
    for era in era_keys
    for name in (
        'spark_gbt_portable.json',
        'heldout_feature_counts.csv',
        'summary.json',
    )
]
if not all(path.is_file() for path in required_transfer):
    print(
        'Run the pre-policy notebook first with the same OUTPUT_DIR, then rerun this cell.'
    )
else:
    transfer_models = {
        era: json.loads(
            (output / era / 'spark_gbt_portable.json').read_text(
                encoding='utf-8'
            )
        )
        for era in era_keys
    }
    heldout_counts = {
        era: pd.read_csv(
            output / era / 'heldout_feature_counts.csv',
            float_precision='round_trip',
            keep_default_na=False,
            dtype={name: str for name in categories},
        )
        for era in era_keys
    }
    for era in era_keys:
        era_summary = json.loads(
            (output / era / 'summary.json').read_text(encoding='utf-8')
        )
        info = transfer_models[era]
        assert (
            info['format'] == 1
            and info['era'] == era
            and info['policy_cutoff'] == CHANGE
        )
        assert (
            info['source_csv'] == era_summary['source_file']
            and info['features'] == base_features
        )
        expected = next(
            row
            for row in era_summary['classifier_results']
            if row['model'] == 'GBT'
        )
        assert (
            heldout_counts[era].inspections.sum() == expected['test_n']
        )

    matrix_rows = []
    for training_era in era_keys:
        source_model = transfer_models[training_era]
        for testing_era in era_keys:
            profile = heldout_counts[testing_era]
            positive = profile.failures.to_numpy()
            negative = profile.inspections.to_numpy() - positive
            assert (positive >= 0).all() and (negative >= 0).all()
            weights = np.r_[negative, positive]
            keep = weights > 0
            labels = np.r_[
                np.zeros(len(profile), dtype=int),
                np.ones(len(profile), dtype=int),
            ][keep]
            scores = np.tile(score_gbt(profile, source_model), 2)[keep]
            predictions = scores >= source_model['threshold']
            matrix_rows.append(
                {
                    'training_era': training_era,
                    'held_out_era': testing_era,
                    'test_n': int(weights.sum()),
                    'test_fail_rate': positive.sum() / weights.sum(),
                    'roc_auc': roc_auc_score(
                        labels, scores, sample_weight=weights[keep]
                    ),
                    'average_precision': average_precision_score(
                        labels, scores, sample_weight=weights[keep]
                    ),
                    'f1': f1_score(
                        labels,
                        predictions,
                        sample_weight=weights[keep],
                        zero_division=0,
                    ),
                }
            )
            if training_era == testing_era:
                saved = json.loads(
                    (output / testing_era / 'summary.json').read_text(
                        encoding='utf-8'
                    )
                )
                expected = next(
                    row
                    for row in saved['classifier_results']
                    if row['model'] == 'GBT'
                )
                # Tiny score ties can be ordered differently by a floating-point implementation.
                assert (
                    abs(
                        matrix_rows[-1]['average_precision']
                        - expected['test_ap']
                    )
                    < 0.001
                )
    model_transfer = pd.DataFrame(matrix_rows)
    model_transfer.to_csv(
        output / 'cross_policy_model_transfer.csv', index=False
    )
    display(model_transfer.round(4))
    scores = model_transfer.pivot(
        index='training_era',
        columns='held_out_era',
        values='average_precision',
    )
    scores = scores.reindex(index=era_keys, columns=era_keys)
    fig, ax = plt.subplots(figsize=(6.4, 4.7), layout='constrained')
    im = ax.imshow(
        scores.to_numpy(),
        vmin=0,
        vmax=max(0.5, float(scores.to_numpy().max())),
        cmap='Blues',
    )
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f'{scores.iloc[i,j]:.3f}',
                ha='center',
                va='center',
            )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=['Pre-policy', 'Post-policy'],
        yticklabels=['Pre-policy', 'Post-policy'],
        xlabel='Held-out inspection period',
        ylabel='Model training period',
        title='GBT transfer across the policy change · average precision',
    )
    fig.colorbar(im, ax=ax, shrink=0.78, label='Average precision')
    fig.savefig(
        output / 'cross_policy_model_transfer.png',
        dpi=160,
        bbox_inches='tight',
    )
    plt.show()


# ### Compare seasonal outcomes, risk and repeat failures
# 
# Compare counts and failure or conditional-pass shares for shared risk levels, inspection types, facility types, and previous-day categories. Compare the same calendar months across eras. Citation counts per visit use the available parsed records. Violation codes themselves are era-specific.

# In[ ]:


source = output / 'before'
keys = ('risk', 'inspection_type', 'month', 'facility', 'previous_status')
if not all((source / f'breakdown_{key}.csv').is_file() for key in keys):
    print(
        'Run the pre-policy notebook first to save the detailed comparison inputs.'
    )
else:
    detail_compare = {}
    for key in keys:
        earlier = pd.read_csv(
            source / f'breakdown_{key}.csv', keep_default_na=False
        )
        later = detail[key]
        merged = earlier.merge(
            later, on='group', suffixes=('_pre', '_post'), how='outer'
        )
        merged['failure_change_pp'] = 100 * (
            merged.failure_rate_post - merged.failure_rate_pre
        )
        merged['conditional_change_pp'] = 100 * (
            merged.conditional_rate_post - merged.conditional_rate_pre
        )
        merged['minimum_n'] = merged[['inspections_pre', 'inspections_post']].min(
            axis=1, skipna=False
        )
        merged = merged.sort_values('minimum_n', ascending=False)
        detail_compare[key] = merged
        merged.to_csv(output / f'comparison_breakdown_{key}.csv', index=False)

    print(
        'Risk, inspection type, facility, and previous-day outcomes shared by both periods'
    )
    highlights = [
        'group',
        'inspections_pre',
        'inspections_post',
        'failure_change_pp',
        'conditional_change_pp',
    ]
    for key in ('risk', 'inspection_type', 'facility', 'previous_status'):
        print(key.replace('_', ' ').capitalize())
        display(
            detail_compare[key]
            .loc[detail_compare[key].minimum_n >= 100, highlights]
            .head(8)
            .round(2)
        )
    months = detail_compare['month'].sort_values('group')
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout='constrained')
    for ax, field, title in (
        (axes[0], 'failure_rate', 'Failure'),
        (axes[1], 'conditional_rate', 'Conditional pass'),
    ):
        ax.plot(
            months.group,
            100 * months[field + '_pre'],
            marker='o',
            label='Pre-policy',
            color=COLORS['before'],
        )
        ax.plot(
            months.group,
            100 * months[field + '_post'],
            marker='s',
            label='Post-policy',
            color=COLORS['after'],
        )
        ax.set(
            xticks=range(1, 13),
            xlabel='Calendar month',
            ylabel='Share of scored visits (%)',
            title=title,
        )
        ax.legend()
    fig.suptitle('Seasonal outcome patterns by policy era')
    fig.savefig(
        output / 'comparison_policy_seasonality.png', dpi=160, bbox_inches='tight'
    )
    plt.show()

    earlier_violations = source / 'violations_per_visit.csv'
    if earlier_violations.is_file():
        citation_change = pd.read_csv(earlier_violations).merge(
            codes_by_outcome, on='outcome', suffixes=('_pre', '_post'), how='outer'
        )
        citation_change.to_csv(
            output / 'comparison_citation_counts.csv', index=False
        )
        print(
            'Violation counts are comparable as recorded counts. Individual code definitions changed in 2018.'
        )
        display(citation_change.round(3))


# ### Compare community-area failure rates across the cutoff
# 
# Match area codes across the two era tables. The change map uses areas that meet the count threshold in both periods. These rates describe observed visits and can reflect changes in inspection mix.

# In[ ]:


# Match area codes across the two era tables.
earlier_areas_file = output / 'before' / 'community_area_rates.csv'
if earlier_areas_file.is_file():
    earlier_areas = pd.read_csv(earlier_areas_file)
    paired_areas = earlier_areas.merge(
        community, on=['area', 'community'], suffixes=('_pre', '_post'), validate='1:1')
    paired_areas['eligible_both'] = ((paired_areas.inspections_pre >= MIN_MAP_VISITS) &
                                     (paired_areas.inspections_post >= MIN_MAP_VISITS))
    paired_areas['change_pp'] = 100 * \
        (paired_areas.failure_rate_post-paired_areas.failure_rate_pre)
    paired_areas.to_csv(output / 'comparison_community_areas.csv', index=False)
    eligible_areas = paired_areas[paired_areas.eligible_both]
    print(f'{len(eligible_areas)} community areas meet the {
          MIN_MAP_VISITS}-visit cutoff in both eras.')
    display(eligible_areas[['community', 'inspections_pre', 'inspections_post', 'change_pp']]
            .assign(absolute_change=lambda d: d.change_pp.abs())
            .nlargest(8, 'absolute_change').drop(columns='absolute_change').round(2))
    values = paired_areas.change_pp.where(
        paired_areas.eligible_both).set_axis(paired_areas.area)
    limit = max(5, float(np.nanmax(np.abs(values)))
                if values.notna().any() else 5)
    draw_community_map(values.to_dict(), plt.get_cmap('RdBu_r'), plt.Normalize(-limit, limit),
                       'Post-policy minus pre-policy (percentage points)',
                       'Observed change in failure rate by Chicago community area',
                       output / 'comparison_community_area_map.png')
else:
    print('Run the pre-policy notebook first to create the earlier community-area table.')


# ### Compare the same establishments across the policy change
# 
# Match scored inspections by positive license number and normalized address. Require the same normalized business name, a scored inspection in both 2010 and 2026, and at least three scored visits on each side of 1 July 2018. Include restaurants, grocery stores, bakeries and convenience stores with a consistent facility type in the comparison windows.
# 
# Use the 12 months on each side of the cutoff. The table shows all three scored outcomes and ranks five examples by inspection coverage before considering their outcomes. The full matching cohort is saved in the results folder. The cutoff comparison describes observed visits. The 2010 and 2026 records establish that the locations were inspected in those years. They cannot establish continuous operation or attribute a change to the policy.
# 

# In[ ]:


# The licence and address identify a location; the name check limits mismatches.
from collections import Counter, defaultdict
import csv
import re

comparison_windows = {
    'before': ('2017-07-01', '2018-07-01'),
    'after': ('2018-07-01', '2019-07-01'),
}
scored_outcomes = ('Pass', 'Pass w/ Conditions', 'Fail')
eligible_facility_types = {'RESTAURANT', 'GROCERY STORE', 'BAKERY', 'CONVENIENCE STORE'}
endpoint_visits = {'2010': set(), '2026': set()}
establishments = defaultdict(lambda: {period: Counter() for period in comparison_windows})
facility_types = defaultdict(set)


def normalize_establishment_field(value):
    """Ignore case, punctuation and spacing differences in names and addresses."""
    return re.sub(r'[^\w]+', ' ', value.upper()).strip()


for period, (window_start, window_end) in comparison_windows.items():
    with cleaned_paths[period].open(encoding='utf-8', newline='') as inspection_file:
        inspections = csv.DictReader(inspection_file, escapechar=chr(92), doublequote=False)
        for inspection in inspections:
            inspection_date = inspection['date']
            inspection_year = inspection_date[:4]
            outcome = inspection['Results']
            if outcome not in scored_outcomes:
                continue
            in_comparison_window = window_start <= inspection_date < window_end
            if inspection_year not in endpoint_visits and not in_comparison_window:
                continue
            license_number = inspection['License #'].strip()
            business_name = normalize_establishment_field(inspection['DBA Name'])
            street_address = normalize_establishment_field(inspection['Address'])
            if not (
                license_number.isdecimal()
                and int(license_number) > 0
                and business_name
                and street_address
            ):
                continue
            establishment_key = (str(int(license_number)), street_address, business_name)
            if inspection_year in endpoint_visits:
                endpoint_visits[inspection_year].add(establishment_key)
            if in_comparison_window:
                establishments[establishment_key][period][outcome] += 1
                observed_type = inspection['Facility Type'].strip().upper()
                facility_types[establishment_key].add(observed_type)

eligible_establishments = []
for establishment_key in endpoint_visits['2010'] & endpoint_visits['2026']:
    if establishment_key not in establishments:
        continue
    if len(facility_types[establishment_key]) != 1:
        continue
    facility_type = next(iter(facility_types[establishment_key]))
    if facility_type not in eligible_facility_types:
        continue
    counts = establishments[establishment_key]
    totals = {period: sum(counts[period].values()) for period in comparison_windows}
    if min(totals.values()) < 3:
        continue
    license_number, street_address, business_name = establishment_key
    result = {
        'license_number': license_number,
        'business_name': business_name,
        'street_address': street_address,
        'facility_type': facility_type,
    }
    outcome_columns = dict(zip(scored_outcomes, ('pass', 'conditional_pass', 'fail')))
    for period in comparison_windows:
        result.update(
            {
                f'{period}_{column}': counts[period][outcome]
                for outcome, column in outcome_columns.items()
            }
        )
        result[f'{period}_scored'] = totals[period]
        result[f'{period}_failure_rate'] = counts[period]['Fail'] / totals[period]
    result['failure_change_pp'] = 100 * (
        result['after_failure_rate'] - result['before_failure_rate']
    )
    eligible_establishments.append(result)

if not eligible_establishments:
    raise ValueError('No long-running establishments meet the comparison criteria.')

# Rank on inspection coverage only. Outcome counts play no role in the ranking.
eligible_establishments.sort(
    key=lambda item: (
        -min(item['before_scored'], item['after_scored']),
        -(item['before_scored'] + item['after_scored']),
        item['business_name'],
        item['street_address'],
        item['license_number'],
    )
)
eligible_establishments = [
    {'case_study': rank <= 5, **item}
    for rank, item in enumerate(eligible_establishments, start=1)
]
result_file = output / 'same_establishment_policy_comparison.csv'
with result_file.open('w', encoding='utf-8', newline='') as comparison_file:
    comparison_writer = csv.DictWriter(
        comparison_file, fieldnames=eligible_establishments[0].keys()
    )
    comparison_writer.writeheader()
    comparison_writer.writerows(eligible_establishments)

number_of_eligible_establishments = len(eligible_establishments)
print(f'{number_of_eligible_establishments:,} establishments meet the eligibility criteria.')
establishment_outcomes = pd.DataFrame(eligible_establishments)
establishment_summary = {}
for period in comparison_windows:
    establishment_summary[period] = {
        'Scored visits': int(establishment_outcomes[f'{period}_scored'].sum()),
        'Pass': int(establishment_outcomes[f'{period}_pass'].sum()),
        'Conditional pass': int(establishment_outcomes[f'{period}_conditional_pass'].sum()),
        'Fail': int(establishment_outcomes[f'{period}_fail'].sum()),
    }
cohort_summary = pd.DataFrame(establishment_summary).T
cohort_summary['Failure rate (%)'] = (
    100 * cohort_summary['Fail'] / cohort_summary['Scored visits']
)
cohort_summary['Conditional pass rate (%)'] = (
    100 * cohort_summary['Conditional pass'] / cohort_summary['Scored visits']
)
display(cohort_summary.round(2))
display(
    establishment_outcomes.loc[
        establishment_outcomes['case_study'],
        [
            'business_name',
            'street_address',
            'before_pass',
            'before_conditional_pass',
            'before_fail',
            'before_scored',
            'after_pass',
            'after_conditional_pass',
            'after_fail',
            'after_scored',
            'failure_change_pp',
        ],
    ].round(2)
)


# ### Draw the report figures from the saved tables
# 
# These figures appear in the written report. The cell reads only the CSV files that both period notebooks saved, so it can be run again on its own after a restart. Each figure is saved in the `report_figures` folder inside the results folder.

# In[ ]:


# Every report figure below is rebuilt from saved CSVs, so the numbers can be checked against the tables.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_root = output if 'output' in globals() else Path(r"D:\chicago food inspection\submission\final\results")
report_figures = results_root / 'report_figures'
report_figures.mkdir(exist_ok=True)
BEFORE, AFTER = '#287A72', '#A44F36'
MODELS = ['GBT', 'Neural Network', 'Logistic Regression', 'Decision Tree', 'Random Forest', 'Linear SVM']
period = lambda era, name: pd.read_csv(results_root / era / name)
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 13,
                     'axes.titlesize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})

# Figure 2: failure-rate change for the five largest facility types in the matched windows.
full = pd.read_csv(results_root / 'comparison_facility_types.csv').set_index('facility')
matched = pd.read_csv(results_root / 'comparison_matched_facility_types.csv').set_index('facility')
top = matched.combined_n.nlargest(5).index
fig, ax = plt.subplots(figsize=(10, 4.2), layout='constrained')
y = np.arange(len(top))
for values, off, colour, label in [(full.loc[top, 'change_pp'], -0.18, BEFORE, 'Full periods'),
                                   (matched.loc[top, 'change_pp'], 0.18, AFTER, '24 months on each side')]:
    ax.barh(y + off, values, height=0.34, color=colour, label=label)
    for yy, v in zip(y + off, values):
        ax.text(v + (0.08 if v >= 0 else -0.08), yy, f'{v:+.2f}', va='center', ha='left' if v >= 0 else 'right', fontsize=10)
ax.set_yticks(y)
ax.set_yticklabels([f.title().replace("'S ", "'s ") for f in top])
ax.set_xlim(min(full.loc[top, 'change_pp'].min(), matched.loc[top, 'change_pp'].min()) - 0.7, None)
ax.invert_yaxis()
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel('Post-policy minus pre-policy failure rate (percentage points)')
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.12))
fig.savefig(report_figures / 'figure02_facility_change.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 6: the three tree models at their validation-selected thresholds.
trees = ['Decision Tree', 'Random Forest', 'GBT']
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained', sharey=True)
for ax, (column, title) in zip(axes, [('test_ap', 'Average precision'), ('test_precision', 'Precision at threshold'),
                                      ('test_recall', 'Recall at threshold')]):
    for era, off, colour, label in [('before', -0.18, BEFORE, 'Before'), ('after', 0.18, AFTER, 'After')]:
        values = period(era, 'model_test.csv').set_index('model').loc[trees, column]
        ax.barh(np.arange(3) + off, values, height=0.34, color=colour, label=label)
        for yy, v in zip(np.arange(3) + off, values):
            ax.text(v + 0.005, yy, f'{v:.3f}', va='center', fontsize=10)
    ax.set_title(title)
    ax.set_xlim(0, 0.42 if column != 'test_recall' else 1.05)
axes[0].set_yticks(range(3))
axes[0].set_yticklabels(trees)
axes[0].invert_yaxis()
axes[0].legend(frameon=False, ncol=2, loc='upper left', bbox_to_anchor=(0, -0.12))
fig.savefig(report_figures / 'figure06_tree_models.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 9: bootstrap intervals for all six classifiers.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout='constrained', sharey=True)
for ax, metric in zip(axes, ['ROC AUC', 'Average precision']):
    highest = 0
    for era, off, colour, label in [('before', -0.18, BEFORE, 'Before'), ('after', 0.18, AFTER, 'After')]:
        d = period(era, 'test_bootstrap_intervals_all.csv')
        d = d[d.metric == metric].set_index('model').loc[MODELS]
        y = np.arange(len(MODELS)) + off
        ax.errorbar(d.estimate, y, xerr=[d.estimate - d.lower_95, d.upper_95 - d.estimate],
                    fmt='o', color=colour, capsize=3, ms=5, label=label)
        for yy, v, upper in zip(y, d.estimate, d.upper_95):
            ax.text(upper + 0.0015, yy, f'{v:.3f}', fontsize=10, va='center', color=colour)
        highest = max(highest, d.upper_95.max())
    ax.set_xlim(right=highest + 0.016)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS)
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.set_title(f'Test {metric}')
    ax.grid(axis='x', alpha=0.25)
axes[0].legend(loc='upper left', frameon=False, ncol=2, bbox_to_anchor=(0, -0.1))
fig.savefig(report_figures / 'figure09_bootstrap_all.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 10: training minus held-out average precision.
fig, ax = plt.subplots(figsize=(9, 4.2), layout='constrained')
y = np.arange(len(MODELS))
for era, off, colour, label in [('before', -0.18, BEFORE, 'Before'), ('after', 0.18, AFTER, 'After')]:
    gap = period(era, 'classifier_split_metrics.csv').set_index('model').loc[MODELS, 'train_minus_test_ap']
    ax.barh(y + off, gap, height=0.34, color=colour, label=label)
    for yy, v in zip(y + off, gap):
        ax.text(v + 0.001, yy, f'{v:.3f}', va='center', fontsize=10)
ax.set_yticks(y)
ax.set_yticklabels(MODELS)
ax.invert_yaxis()
ax.set_xlim(0, 0.118)
ax.set_xlabel('Training AP minus test AP')
ax.set_title('Gap between training and held-out average precision')
ax.legend(frameon=False, loc='lower right')
fig.savefig(report_figures / 'figure10_overfitting_gap.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 11: how many coefficients each L1 strength keeps, and what that does to validation AUC.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout='constrained')
for era, colour, label in [('before', BEFORE, 'Before'), ('after', AFTER, 'After')]:
    d = period(era, 'logistic_l1_sparsity.csv')
    label = f'{label} ({d.total_coefficients.iloc[0]} coefficients)'
    axes[0].plot(d.regParam, d.nonzero_coefficients, 'o-', color=colour, label=label)
    axes[1].plot(d.regParam, d.validation_auc, 'o-', color=colour, label=label)
for ax in axes:
    ax.set_xscale('log')
    ax.set_xlabel('L1 penalty strength (regParam)')
    ax.grid(alpha=0.25)
axes[0].set_ylabel('Non-zero coefficients')
axes[0].set_title('Coefficients kept by L1')
axes[0].legend(frameon=False)
axes[1].set_ylabel('Validation ROC AUC')
axes[1].set_title('Validation ROC AUC')
axes[1].axhline(0.5, color='grey', ls='--', lw=1)
axes[1].text(0.00012, 0.508, '0.5 = every visit gets the same score', fontsize=10, color='grey')
fig.savefig(report_figures / 'figure11_l1_sparsity.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 12: the ten largest coefficients of the selected logistic model in each period.
def readable(name):
    return (name.replace('inspection_type_vector_', 'Type: ').replace('facility_vector_', 'Facility: ')
                .replace('risk_vector_', 'Risk: ').replace('log_prior_count', 'Earlier visits (log)')
                .replace('prior_rate', 'Earlier failure share')).title()

fig, axes = plt.subplots(2, 1, figsize=(8.6, 9.2), layout='constrained')
for ax, (era, colour, title) in zip(axes, [('before', BEFORE, 'Before 1 July 2018'), ('after', AFTER, 'From 1 July 2018')]):
    d = period(era, 'logistic_coefficients.csv').head(10).iloc[::-1]
    ax.barh([readable(f) for f in d.feature], d.coefficient, color=[colour if v > 0 else '#9AA5AE' for v in d.coefficient])
    for i, (v, odds) in enumerate(zip(d.coefficient, d.odds_ratio)):
        ax.text(v + (0.012 if v > 0 else -0.012), i, f'OR {odds:.2f}', va='center', ha='left' if v > 0 else 'right', fontsize=10.5)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_title(title)
    ax.set_xlabel('Coefficient (change in log-odds per SD)')
    limit = d.coefficient.abs().max() * 1.5
    ax.set_xlim(-limit, limit)
fig.savefig(report_figures / 'figure12_coefficients.png', dpi=170, bbox_inches='tight')
plt.show()

# Figure 13: gradient descent loss for the small three-feature model.
fig, ax = plt.subplots(figsize=(8, 3.4), layout='constrained')
for era, colour, label in [('before', BEFORE, 'Before'), ('after', AFTER, 'After')]:
    d = period(era, 'gradient_descent.csv')
    ax.plot(d.iteration, d.training_loss, color=colour, lw=2, label=f'{label} (final {d.training_loss.iloc[-1]:.4f})')
ax.set_xlabel('Iteration')
ax.set_ylabel('Training log-loss')
ax.set_title('Gradient descent on three numeric features')
ax.grid(alpha=0.25)
ax.legend(frameon=False)
fig.savefig(report_figures / 'figure13_gradient_descent.png', dpi=170, bbox_inches='tight')
plt.show()

print('Report figures saved to:', report_figures)
print(sorted(item.name for item in report_figures.glob('*.png')))


# ### Compare the extensions across the two periods
# 
# The two period notebooks each saved their facility risk profiles and improved-model scores. This cell reads both and lines them up.

# In[ ]:


extension_rows = []
for era_name in ('before', 'after'):
    comparison_file = output / era_name / 'improved_model_comparison.csv'
    profile_file = output / era_name / 'facility_risk_profiles.csv'
    if not (comparison_file.is_file() and profile_file.is_file()):
        print('Run the', era_name, 'notebook first to compare the extensions.')
        continue
    scores = pd.read_csv(comparison_file).assign(period=era_name)
    extension_rows.append(scores)
    profiles = pd.read_csv(profile_file)
    print(f'\n{era_name.title()} July 2018 · facility risk profiles')
    display(profiles[['risk_level', 'facility_years', 'visits', 'failures', 'failure_rate', 'profile']].round(4))
if len(extension_rows) == 2:
    extension_scores = pd.concat(extension_rows, ignore_index=True)
    extension_scores.to_csv(output / 'comparison_improved_models.csv', index=False)
    summary = extension_scores.pivot_table(
        index=['model', 'version'], columns='period',
        values=['test_ap', 'test_precision', 'precision_top_10pct', 'test_accuracy'],
    )
    display(summary.round(4))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout='constrained', sharey=True)
    for ax, era_name in zip(axes, ('before', 'after')):
        block = extension_scores[extension_scores.period == era_name].pivot(index='model', columns='version', values='test_ap')
        block = block.sort_values('With visit history', ascending=False)
        x = np.arange(len(block))
        ax.bar(x - 0.2, block['Original inputs'], 0.4, color='#9fb4c7', label='Original inputs')
        ax.bar(x + 0.2, block['With visit history'], 0.4, color='#2f6690', label='With visit history')
        ax.set_xticks(x, block.index, rotation=30, ha='right', fontsize=8)
        ax.set_title('Before July 2018' if era_name == 'before' else 'From July 2018')
    axes[0].set_ylabel('Test average precision')
    axes[0].legend(fontsize=8)
    fig.savefig(output / 'comparison_improved_models.png', dpi=160, bbox_inches='tight')
    plt.show()


# ## References and repeatability
# 
# - City of Chicago Data Portal, Food Inspections, dataset 4ijn-s7e5. Snapshot dated 13 November 2026. The City documents the 1 July 2018 procedure change on the dataset page.
# - Tang Li, Big Data Analytics lectures 1–9, Yunnan University. The historical notebook replay follows the DStream concepts from Lesson 8; descriptive and flow charts follow Lesson 9.
# - Group 19. Local Jupyter cleaning audit and period summaries, generated from the packaged City archive.

# ### Close the Spark session
# 
# Stop Spark and release its resources after the tables and figures have been created.

# In[ ]:


spark.stop()


# ### Prediction examples and forecast against actual
# 
# This cell runs on its own. It reads only files that earlier cells saved in results/ERA: the trained Spark GBT exported as spark_gbt_portable.json (checked earlier against Spark's own probabilities), the held-out test visits grouped by their inputs (heldout_feature_counts.csv) and the monthly counts. It scores every held-out visit with the saved model, checks the counts against model_test.csv, then saves example predictions and the twelve monthly forecasts beside their real values.

# In[ ]:


import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ERA = 'after'
here = Path.cwd().resolve()
era_dir = next(d / 'results' / ERA for d in (here, *here.parents) if (d / 'results' / ERA / 'spark_gbt_portable.json').is_file())
bundle = json.loads((era_dir / 'spark_gbt_portable.json').read_text(encoding='utf-8'))
held = pd.read_csv(era_dir / 'heldout_feature_counts.csv')

def design_matrix(profile):
    groups = bundle['encoding']
    matrix = np.zeros((len(profile), sum(g['size'] for g in groups) + 3))
    start = 0
    for group in groups:
        ids = profile[group['name']].map(group['codes']).fillna(group['unknown']).to_numpy(dtype=int)
        present = ids >= 0
        matrix[np.flatnonzero(present), start + ids[present]] = 1.0
        start += group['size']
    matrix[:, start:] = profile[bundle['features'][-3:]].to_numpy(dtype=float)
    return matrix

def gbt_probability(profile):
    matrix = design_matrix(profile)
    margin = np.zeros(len(profile))
    def walk(node, rows, weight):
        if len(rows) == 0:
            return
        if 'value' in node:
            margin[rows] += weight * node['value']
            return
        values = matrix[rows, node['column']]
        left = values <= node['threshold'] if 'threshold' in node else np.isin(values, node['left_categories'])
        walk(node['left'], rows[left], weight)
        walk(node['right'], rows[~left], weight)
    for tree, weight in zip(bundle['trees'], bundle['tree_weights']):
        walk(tree, np.arange(len(profile)), weight)
    return 1.0 / (1.0 + np.exp(-2.0 * margin))

held['predicted_failure_probability'] = gbt_probability(held)
held['flagged'] = held['predicted_failure_probability'] >= bundle['threshold']
counts = {
    'tp': int(held.loc[held.flagged, 'failures'].sum()),
    'fp': int((held.loc[held.flagged, 'inspections'] - held.loc[held.flagged, 'failures']).sum()),
    'fn': int(held.loc[~held.flagged, 'failures'].sum()),
    'tn': int((held.loc[~held.flagged, 'inspections'] - held.loc[~held.flagged, 'failures']).sum()),
}
saved = pd.read_csv(era_dir / 'model_test.csv').set_index('model').loc['GBT']
assert all(counts[k] == int(saved[k]) for k in counts), (counts, saved[list(counts)].to_dict())
print(f'{ERA}: the saved GBT scored {int(held.inspections.sum()):,} held-out visits and reproduced the saved counts:', counts)

# Example predictions: the ten largest facility and inspection-type groups in the held-out visits.
# The predicted value is the average of the model's probabilities over the visits in the group.
held['weighted_probability'] = held.predicted_failure_probability * held.inspections
groups = (held.groupby(['facility', 'inspection_type'], as_index=False)[['inspections', 'failures', 'weighted_probability']].sum()
          .nlargest(10, 'inspections'))
groups['average_predicted_probability'] = groups.weighted_probability / groups.inspections
groups['observed_failure_share'] = groups.failures / groups.inspections
examples = groups.drop(columns='weighted_probability').sort_values('average_predicted_probability', ascending=False)
examples.to_csv(era_dir / 'gbt_prediction_examples.csv', index=False)

# Group every held-out visit by its predicted probability and compare with the observed failure share.
held['probability_band'] = pd.cut(held.predicted_failure_probability, [0, .1, .15, .2, .25, .3, .35, .4, 1.0], right=False).astype(str)
bands = held.groupby('probability_band', as_index=False, sort=False)[['inspections', 'failures', 'weighted_probability']].sum()
bands = bands.sort_values('probability_band')
bands['average_predicted_probability'] = bands.weighted_probability / bands.inspections
bands['observed_failure_share'] = bands.failures / bands.inspections
bands = bands.drop(columns='weighted_probability')
bands.to_csv(era_dir / 'gbt_prediction_bands.csv', index=False)

# Monthly forecasts beside the real counts, with the same inputs, split and settings as the forecast cell.
monthly = pd.read_csv(era_dir / 'monthly_counts.csv').iloc[1:-1].copy()
months = pd.PeriodIndex(monthly.year_month, freq='M')
monthly['lag1'] = monthly.inspections.shift(1)
monthly['lag12'] = monthly.inspections.shift(12)
monthly['month_sin'] = np.sin(2 * np.pi * months.month / 12)
monthly['month_cos'] = np.cos(2 * np.pi * months.month / 12)
monthly = monthly.dropna()
train, test = monthly.iloc[:-12], monthly.iloc[-12:].copy()
inputs = ['lag1', 'lag12', 'month_sin', 'month_cos']
linear = LinearRegression().fit(train[inputs], train.inspections)
svr = make_pipeline(StandardScaler(), SVR(C=400, epsilon=40)).fit(train[inputs], train.inspections)
forecast = pd.DataFrame({
    'month': test.year_month.to_numpy(),
    'real_scored_visits': test.inspections.astype(int).to_numpy(),
    'same_month_last_year': test.lag12.astype(int).to_numpy(),
    'linear_regression': np.clip(linear.predict(test[inputs]), 0, None).round(1),
    'svr': np.clip(svr.predict(test[inputs]), 0, None).round(1),
})
forecast.to_csv(era_dir / 'monthly_volume_predictions.csv', index=False)
print('Forecast MAE (visits):',
      {name: round(mean_absolute_error(forecast.real_scored_visits, forecast[name]), 1)
       for name in ['same_month_last_year', 'linear_regression', 'svr']})

pd.set_option('display.width', 200)
print('\nLargest held-out groups: average predicted failure probability against the observed failure share')
print(examples.round(3).to_string(index=False))
print('\nAll held-out visits grouped by predicted probability')
print(bands.round(3).to_string(index=False))
print('\nTwelve test months: real scored visits against the forecasts')
print(forecast.to_string(index=False))

