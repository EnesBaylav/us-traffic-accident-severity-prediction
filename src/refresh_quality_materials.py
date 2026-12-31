"""Refresh summaries/manifests from completed TASK-05 audit, never raw CSV."""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location(
    "audit", ROOT / "src/05_data_quality_audit.py"
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
started = time.perf_counter()
s = json.loads((a.TASK / "TASK_05_SUMMARY.json").read_text(encoding="utf-8"))


def read(name):
    return pd.read_csv(a.TABLE / (name + ".csv"))


num, cat, dates, quality, eligible, conflict, cross = [
    read(n)
    for n in [
        "numerical_validity_summary",
        "categorical_validity_summary",
        "datetime_validity_summary",
        "zero_variance_summary",
        "post_quality_sampling_feasibility",
        "conflicting_label_summary",
        "cross_partition_duplicate_summary",
    ]
]
reg = read("data_quality_decision_register").to_dict("records")
reg = a.supplement_decisions(reg, num, cat, dates)
reg = (
    pd.DataFrame(reg)
    .drop_duplicates(["issue_type", "rule_id", "affected_features"])
    .to_dict("records")
)
a.table("data_quality_decision_register", pd.DataFrame(reg))

# Re-export only derived audit tables with explicit reusable manifest schemas.
db = duckdb.connect(str(a.QUALITY / "audit_v1.duckdb"), read_only=True)
a.parquet(
    db,
    "SELECT *, 'D002' AS rule_id, 'Verified non-target raw equality; identity and conflict rules determine proposed exclusion' AS reason FROM nontarget_verified_members",
    "verified_nontarget_record_groups.parquet",
)
a.parquet(
    db,
    "SELECT *, 'L001' AS rule_id, 'QUARANTINE_CONFIRMED_CONFLICT' AS decision, 'Confirmed non-target identity with development-only label disagreement; labels unchanged' AS reason FROM confirmed_conflict_rows",
    "confirmed_development_conflict_rows.parquet",
)
a.parquet(
    db,
    "SELECT DISTINCT *, 'Predeclared nonfinite, parse or mathematical validity bound failed; see rule_id definition' AS reason FROM invalid_cells",
    "invalid_numeric_cells.parquet",
)
relaxed = db.execute(
    "SELECT * FROM read_parquet(?)",
    [str(a.QUALITY / "relaxed_boundary_candidates.parquet")],
).df()
casts = []
for c in relaxed.columns:
    dtype = (
        "BIGINT"
        if c.startswith("raw_row_index")
        else "DOUBLE"
        if c in ["seconds", "distance_m"]
        else "VARCHAR"
    )
    casts.append(f'CAST("{c}" AS {dtype}) AS "{c}"')
db.register("relaxed_refresh", relaxed)
a.parquet(
    db,
    "SELECT " + ",".join(casts) + " FROM relaxed_refresh",
    "relaxed_boundary_candidates.parquet",
)
chronology = (
    db.execute(
        "SELECT count(*) FROM records WHERE _partition <> CASE WHEN _start >= TIMESTAMP '2016-01-01' AND _start < TIMESTAMP '2020-05-01' THEN 'TRAIN' WHEN _start >= TIMESTAMP '2020-05-01' AND _start < TIMESTAMP '2022-01-01' THEN 'VALIDATION' WHEN _start >= TIMESTAMP '2022-01-01' AND _start < TIMESTAMP '2023-04-01' THEN 'TEST' ELSE 'UNASSIGNED' END"
    ).fetchone()[0]
    == 0
)
db.close()

from quality_figures import create

s["generated_figures"] = create(
    s["totals"], num, cat, quality, eligible, pd.DataFrame(reg)
)
fixture = subprocess.run(
    [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        str(ROOT / "tests"),
        "-p",
        "test_task05_quality.py",
    ],
    cwd=ROOT,
    capture_output=True,
    text=True,
)
a.dump(
    a.QUALITY / "sql_fixture_test_results.json",
    {
        "command": "python -m unittest discover -s tests -p test_task05_quality.py",
        "returncode": fixture.returncode,
        "output": fixture.stdout + fixture.stderr,
    },
)

checks = []


def check(name, success):
    checks.append({"check": name, "status": "PASS" if success else "FAIL"})


check(
    "SQL fixtures including train-mode aggregation pass after final code edits",
    fixture.returncode == 0,
)
check(
    "Actual event timestamps reconcile with chronological assignments; no future rows moved",
    chronology,
)
check(
    "TRAIN statistics use exact TRAIN population denominator",
    (quality.nonmissing_count + quality.missing_count).eq(3328427).all(),
)
check(
    "Only existing constant features excluded; diagnostic rare features retained",
    set(
        quality.loc[
            quality.decision.eq("EXCLUDE_ZERO_VARIANCE_FEATURE"), "feature"
        ]
    )
    == {"Country", "Turning_Loop"}
    and not quality.loc[
        quality.feature.isin(
            ["Roundabout", "Bump", "Traffic_Calming", "No_Exit"]
        ),
        "decision",
    ]
    .str.startswith("EXCLUDE")
    .any(),
)
check(
    "All 13 requested tables present",
    len(a.OWN_TABLES) == 13
    and all((a.TABLE / (x + ".csv")).exists() for x in a.OWN_TABLES),
)
image_checks = []
for name in s["generated_figures"]:
    with Image.open(a.FIG / name) as im:
        image_checks.append(
            im.format == "PNG"
            and all(abs(v - 300) < 1 for v in im.info.get("dpi", (0, 0)))
        )
check(
    "All five PNG figures have 300 DPI metadata",
    len(image_checks) == 5 and all(image_checks),
)
db = duckdb.connect()
manifest_checks = []
for path in a.QUALITY.glob("*.parquet"):
    columns = {
        x[0]
        for x in db.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
        ).fetchall()
    }
    manifest_checks.append(
        "rule_id" in columns
        and "reason" in columns
        and any(c.startswith("raw_row_index") for c in columns)
    )
check(
    "Every Parquet audit manifest contains row-index key, rule ID and reason",
    all(manifest_checks),
)
invalid_count = db.execute(
    "SELECT count(*) FROM read_parquet(?)",
    [str(a.QUALITY / "invalid_numeric_cells.parquet")],
).fetchone()[0]
check(
    "Saved hard-invalid numeric manifest matches summary cells",
    invalid_count == s["totals"]["hard_invalid_unique_numeric_cells"],
)
db.close()
s["validation"] = list(
    {c["check"]: c for c in s["validation"] + checks}.values()
)
s["passed_checks"] = sum(c["status"] == "PASS" for c in s["validation"])
s["failed_checks"] = sum(c["status"] == "FAIL" for c in s["validation"])
s["status"] = "COMPLETE_WITH_WARNINGS" if not s["failed_checks"] else "FAILED"
s["material_refresh"] = {
    "scope": "Existing aggregate tables and audit store only; zero raw CSV reads",
    "elapsed_seconds": round(time.perf_counter() - started, 3),
    "source": "src/refresh_quality_materials.py using src/05_data_quality_audit.py and src/quality_figures.py",
}
s["current_quality_disk_bytes"] = sum(
    p.stat().st_size for p in a.QUALITY.rglob("*") if p.is_file()
)
a.report(s, num, cat, dates, quality, eligible, conflict, cross)
a.dump(a.TASK / "TASK_05_SUMMARY.json", s)
terminal = a.terminal_summary(s, quality, eligible, dates, cross)
(a.TASK / "TASK_05_TERMINAL.txt").write_text(terminal, encoding="utf-8")
with (a.TASK / "TASK_05_RUN.log").open("a", encoding="utf-8") as log:
    log.write(
        "\nFinal summary/manifest schema refresh: zero raw CSV passes.\n"
        + fixture.stdout
        + fixture.stderr
        + f"Final checks: {s['passed_checks']} PASS, {s['failed_checks']} FAIL.\n"
    )
print(terminal)
