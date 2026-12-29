"""Build the Chicago Annual Inspection Journal from the saved Jupyter runs."""

import argparse
import base64
import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = ROOT / "results"
output = (
    ROOT / "webapp" / "Chicago_Annual_Inspection_Journal.html"
)


def rows(f, e):
    with (r / e / (f + ".csv")).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        out = list(csv.DictReader(stream))
    # Plain labels for the two input sets of the classifiers.
    labels = {"Chapter 5 features": "Original inputs", "Improved features": "With visit history"}
    for row in out:
        for k, v in row.items():
            if v in labels:
                row[k] = labels[v]
    return out


def collect_results():
    data = {}
    annual = collections.defaultdict(
        lambda: [0, 0]
    )
    for e in ["before", "after"]:
        a = json.loads(
            (r / e / "summary.json").read_text()
        )
        agg = collections.defaultdict(
            lambda: [0, 0]
        )
        for row in rows("facility_year", e):
            facility = row["facility"]
            year = row["year"]
            visits = int(row["inspections"])
            failed = int(row["failures"])
            assert abs(failed / visits - float(row["failure_rate"])) < 1e-8
            annual[facility, year][0] += visits
            annual[facility, year][1] += failed
            agg[year][0] += visits
            agg[year][1] += failed
        for year, (n, f) in agg.items():
            months = [
                m
                for m in rows(
                    "monthly_counts", e
                )
                if m["year_month"].startswith(
                    year
                )
            ]
            assert [
                sum(int(m[k]) for m in months)
                for k in (
                    "inspections",
                    "failures",
                )
            ] == [n, f]
        assert (
            sum(z[0] for z in agg.values())
            == a["scored"]
            and sum(z[1] for z in agg.values())
            == a["failures"]
        )
    assert len(annual) == 2293
    data["Group 19 • Annual register"] = [
        [
            "Facility type",
            "Year",
            "Scored visits",
            "Failures",
            "Failure rate",
            "Coverage",
        ]
    ] + [
        [
            g,
            y,
            n,
            f,
            f"{f/n:.3%}",
            (
                "Through 10 Nov"
                if y == "2026"
                else (
                    "Both periods"
                    if y == "2018"
                    else (
                        "Earlier"
                        if y < "2018"
                        else "Later"
                    )
                )
            ),
        ]
        for (g, y), (n, f) in sorted(
            annual.items(),
            key=lambda t: (
                t[0][1],
                -t[1][0],
                t[0][0],
            ),
        )
    ]
    # Chapter 10 extensions, shown near the top of the menu.
    profiles = [["Period", "Risk level", "Facility-years", "Visits", "Failures", "Failure rate", "Main features"]]
    scores = [["Period", "Classifier", "Inputs", "Setting", "Test AP", "Test ROC AUC", "Accuracy",
               "Always-pass accuracy", "Precision", "Recall", "Precision in top 10%"]]
    for e, label in [("before", "Earlier"), ("after", "Later")]:
        for row in rows("facility_risk_profiles", e):
            profiles.append([label, row["risk_level"], row["facility_years"], row["visits"], row["failures"],
                             f"{float(row['failure_rate']):.1%}", row["profile"]])
        for row in rows("improved_model_comparison", e):
            scores.append([label, row["model"], row["version"], row["setting"], f"{float(row['test_ap']):.3f}",
                           f"{float(row['test_auc']):.3f}", f"{float(row['test_accuracy']):.1%}",
                           f"{float(row['always_pass_accuracy']):.1%}", f"{float(row['test_precision']):.1%}",
                           f"{float(row['test_recall']):.1%}", f"{float(row['precision_top_10pct']):.1%}"])
    data["Group 19 • Facility risk profiles (K-means)"] = profiles
    data["Group 19 • Improved classifiers"] = scores
    files = 0
    for e, prefix in [
        ("", "Comparison"),
        ("before", "Earlier"),
        ("after", "Later"),
    ]:
        for file in sorted(
            (r / e).glob("*.csv")
        ):
            if (
                file.name
                == "VKR_cell_scores.csv"
            ):
                continue
            rec = rows(file.stem, e)
            keys = [
                k
                for k in rec[0]
                if k
                not in [
                    "license_number",
                    "business_name",
                    "street_address",
                ]
            ]
            data[
                prefix
                + " • "
                + file.stem.replace("_", " ")
            ] = [keys] + [
                [row[k] for k in keys]
                for row in rec
            ]
            files += 1
        if e:
            a = json.loads(
                (
                    r / e / "summary.json"
                ).read_text()
            )
            for key in [
                "cluster_costs",
                "annual",
            ]:
                v = a[key]
                data[
                    prefix
                    + " • "
                    + key.replace("_", " ")
                ] = [list(v[0])] + [
                    list(t.values()) for t in v
                ]
            p = next(
                (r.parent / "notebooks").glob(
                    "*"
                    + (
                        "Pre"
                        if e == "before"
                        else "Post"
                    )
                    + "*.ipynb"
                )
            )
            cs = [
                c
                for c in json.loads(
                    p.read_text(encoding="utf8")
                )["cells"]
                if c["cell_type"] == "code"
            ]
            labels = {
                26: [
                    "K-means costs",
                    "Seed sensitivity",
                    "Cluster totals",
                ],
                28: ["Spectral cross-tab"],
            }
            for (
                number,
                titles,
            ) in labels.items():
                outputs = cs[number - 1][
                    "outputs"
                ]
                texts = [
                    "".join(
                        o.get("data", {}).get(
                            "text/plain", []
                        )
                    )
                    for o in outputs
                ]
                tables = [
                    text
                    for text in texts
                    if text.strip()
                    and not text.startswith("<")
                ]
                for title, text in zip(
                    titles, tables, strict=True
                ):
                    data[
                        prefix + " • " + title
                    ] = text
    data["Comparison • Policy summary"] = (
        json.dumps(
            json.loads(
                (
                    r / "comparison.json"
                ).read_text()
            ),
            indent=2,
        )
    )
    for file in sorted(r.rglob("*.png")):
        data[
            file.relative_to(r)
            .as_posix()
            .replace("/", " / ")
            .replace("_", " ")[:-4]
        ] = (
            "data:image/png;base64,"
            + base64.b64encode(
                file.read_bytes()
            ).decode()
        )

    print(
        f"{files} CSV tables, {len(annual)} annual rows, {len(data)} entries"
    )
    return data


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Chicago Annual Inspection Journal</title>
<style>body{font:16px/1.45 'Segoe UI',sans-serif;margin:3vh 5vw;color:#16364c;background:#f4f8fa}h1{margin:4px 0;font-size:30px}b,a{color:#10685f}select,input,button{border:1px solid #a1b6c0;border-radius:6px;padding:9px;font:inherit;background:white;color:inherit;max-width:100%}button{cursor:pointer}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}section{max-height:60vh;overflow:auto;background:white}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:7px 12px;white-space:nowrap}th{text-align:right;background:#183d55;color:white;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eaf1f3}tr:hover{background:#fff0cb}img{display:block;max-width:100%;margin:auto}pre{padding:14px}small{display:block;margin:10px 0}nav[hidden]{display:none}button:disabled{opacity:.48;cursor:default}
button:enabled:hover{background:#e0f0ec}td:nth-child(2),th:nth-child(2){text-align:left}
td:first-child{width:3em;color:#4e6879}#count{font-variant-numeric:tabular-nums;font-weight:600}
#page{min-width:4.9em}#nav{position:sticky;top:0;background:#f4f8fa;z-index:2;padding:4px 0}
</style>
<b>GROUP 19 &nbsp; / &nbsp; CHICAGO FOOD INSPECTIONS</b><h1>Chicago Annual Inspection Journal</h1>
273,133 scored visits · 61,245 failures · 4 January 2010 to 10 November 2026<br>Extensions: K-means facility risk profiles and classifiers with added pre-visit history (report Sections 4.11 and 4.12)
<nav><select aria-label="Result" id="pick"></select><input id="find" type="search" placeholder="Filter rows, e.g. school" aria-label="Filter rows"><button id="reset">Annual register</button></nav>
<div id="note"></div><nav id="nav" aria-label="Result pages">
<button type="button" id="prev">Previous</button>
<label>Page <select id="page" aria-label="Page number"></select></label>
<span id="total"></span><button type="button" id="next">Next</button>
<label>Rows per page <select id="size"><option>25</option><option>50</option><option selected>100</option></select></label>
<span id="count" role="status" aria-live="polite"></span></nav>
<section id="out"></section><small>Earlier covers visits before 1 July 2018. Later starts on that date. The annual register pools both halves of 2018. The period tables retain each half separately. Rates in source tables are fractions unless marked as percentages or percentage points. Blank fields indicate unavailable or inapplicable results. Identifying columns are omitted from the matched premises table.</small>
<a href="../results/before/animated_monthly_failure.html">Earlier monthly replay</a> &nbsp; <a href="../results/after/animated_monthly_failure.html">Later monthly replay</a>
<script>
const data=DATA;
const byId = id => document.getElementById(id);
const picker = byId('pick'), search = byId('find'), output = byId('out');
const pages = byId('page'), size = byId('size');
let page = 1, matches = [], headings = [];

function add(parent, tag, text) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    parent.append(node);
    return node;
}

function showPage(requested) {
    const limit = Number(size.value);
    const total = Math.ceil(matches.length / limit);
    page = Math.max(1, Math.min(requested, total));
    const start = (page - 1) * limit;
    const end = Math.min(start + limit, matches.length);
    const visible = matches.slice(start, end);

    pages.value = String(page);
    pages.disabled = total <= 1;
    byId('prev').disabled = page <= 1;
    byId('next').disabled = page >= total;
    byId('total').textContent = 'of ' + total;
    byId('count').textContent = total
        ? 'Rows ' + (start + 1) + '–' + end + ' of ' + matches.length.toLocaleString()
        : 'No matching rows';
    output.replaceChildren();
    if (!total) return;
    const table = add(output, 'table');
    const header = add(add(table, 'thead'), 'tr');
    add(header, 'th', '#');
    for (const field of headings) add(header, 'th', field.replaceAll('_', ' '));
    const body = add(table, 'tbody');
    visible.forEach((values, index) => {
        const row = add(body, 'tr');
        add(row, 'td', start + index + 1);
        for (const value of values) add(row, 'td', value);
    });
    output.scrollTo(0, 0);
}

function filterRows() {
    const query = search.value.trim().toLowerCase();
    matches = data[picker.value].slice(1).filter(row =>
        !query || row.join(' ').toLowerCase().includes(query)
    );
    pages.replaceChildren();
    const total = Math.ceil(matches.length / Number(size.value));
    if (!total) pages.add(new Option('0', '1'));
    for (let i = 1; i <= total; i++) pages.add(new Option(i, i));
    showPage(1);
}

function selectResult() {
    const value = data[picker.value];
    const tabular = Array.isArray(value);
    output.replaceChildren();
    search.value = '';
    search.disabled = !tabular;
    byId('nav').hidden = !tabular;
    byId('note').textContent = picker.selectedIndex === 0
        ? 'Failures divided by scored inspections. A rate based on fewer than 30 visits can change sharply with one inspection.'
        : '';
    if (tabular) {
        headings = value[0];
        filterRows();
    } else if (value.startsWith('data:')) {
        const image = add(output, 'img');
        image.src = value;
        image.alt = picker.value;
    } else {
        add(output, 'pre', value);
    }
}

for (const name of Object.keys(data)) picker.add(new Option(name, name));
picker.addEventListener('change', selectResult);
search.addEventListener('input', filterRows);
size.addEventListener('change', filterRows);
pages.addEventListener('change', () => showPage(Number(pages.value)));
byId('prev').addEventListener('click', () => showPage(page - 1));
byId('next').addEventListener('click', () => showPage(page + 1));
byId('reset').addEventListener('click', () => {
    picker.selectedIndex = 0;
    selectResult();
});
selectResult();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with the submitted HTML without writing files",
    )
    args = parser.parse_args()
    data = collect_results()
    payload = json.dumps(data).replace(
        "<", r"\u003c"
    )
    contents = (
        html.replace(
            "=DATA;", "=" + payload + ";"
        )
        .replace("\n", "\r\n")
        .encode("utf-8")
    )
    if args.check:
        if output.read_bytes() != contents:
            raise SystemExit(
                "The generated HTML differs from the saved copy."
            )
        print(
            "Verified byte-for-byte match:",
            output,
        )
    else:
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(contents)
        print("Saved", output)


if __name__ == "__main__":
    main()
