"""TASK-01: strict, bounded-memory validation of the unchanged raw CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import platform
import shutil
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
TASKS = ROOT / "reports" / "tasks"
NA_TOKENS = {
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
}
SENTINELS = {
    "unknown",
    "unk",
    "missing",
    "not available",
    "?",
    "-",
    "--",
    "-999",
    "-9999",
    "9999",
    "none",
    "null",
    "n/a",
    "na",
}
DATETIMES = ["Start_Time", "End_Time", "Weather_Timestamp"]
NUMERIC = [
    "Severity",
    "Start_Lat",
    "Start_Lng",
    "End_Lat",
    "End_Lng",
    "Distance(mi)",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
BOOLEAN = [
    "Amenity",
    "Bump",
    "Crossing",
    "Give_Way",
    "Junction",
    "No_Exit",
    "Railway",
    "Roundabout",
    "Station",
    "Stop",
    "Traffic_Calming",
    "Traffic_Signal",
    "Turning_Loop",
]
NUM_CANDIDATES = [
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
CAT_CANDIDATES = [
    "State",
    "Timezone",
    "Wind_Direction",
    "Weather_Condition",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Nautical_Twilight",
    "Astronomical_Twilight",
]
AUDIT_EXCLUSIONS = {
    "ID": ("IDENTIFIER", "Record identifier, no event context."),
    "Severity": (
        "TARGET",
        "Reported traffic impact level, four-class target.",
    ),
    "Source": (
        "METADATA",
        "Provider label may encode provider-specific severity policies.",
    ),
    "Start_Time": (
        "REVIEW_REQUIRED",
        "Local event time; future task may derive time features.",
    ),
    "End_Time": (
        "POTENTIAL_LEAKAGE",
        "End time becomes known after the event begins.",
    ),
    "End_Lat": (
        "POTENTIAL_LEAKAGE",
        "Final affected-area extent may be updated later.",
    ),
    "End_Lng": (
        "POTENTIAL_LEAKAGE",
        "Final affected-area extent may be updated later.",
    ),
    "Distance(mi)": (
        "POTENTIAL_LEAKAGE",
        "Reported affected distance may be revised later.",
    ),
    "Description": (
        "POTENTIAL_LEAKAGE",
        "Free text can include impact, closure or later updates.",
    ),
    "Weather_Timestamp": (
        "METADATA",
        "Weather availability requires comparison to event time.",
    ),
    "Street": (
        "REVIEW_REQUIRED",
        "High-cardinality location; availability and representation review.",
    ),
    "City": (
        "REVIEW_REQUIRED",
        "Location category; representation and availability review.",
    ),
    "County": (
        "REVIEW_REQUIRED",
        "Location category; representation and availability review.",
    ),
    "Zipcode": (
        "REVIEW_REQUIRED",
        "Geographic code; preserve leading zeroes and review granularity.",
    ),
    "Country": (
        "REVIEW_REQUIRED",
        "Check constant content before later feature selection.",
    ),
    "Airport_Code": (
        "REVIEW_REQUIRED",
        "Weather-station proxy; assignment availability needs review.",
    ),
    "Turning_Loop": (
        "REVIEW_REQUIRED",
        "Check observed variance before later feature selection.",
    ),
}
SECTIONS = [
    "Executive Summary",
    "Project Initialization",
    "Dataset Provenance",
    "Dataset Shape and Schema",
    "Missing Value Summary",
    "Target Class Distribution",
    "Academic Constraint Compliance",
    "Preliminary Leakage Assessment",
    "Temporal Split Feasibility",
    "Computational Resource Assessment",
    "Generated Artifacts",
    "Limitations and Risks",
    "Final Task Status",
]


class ResourceMonitor:
    """Sample process working set and use Windows' OS peak working set if available."""

    def __init__(self):
        self.started = time.perf_counter()
        self.process = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _measure(self):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss, getattr(info, "peak_wset", 0))

    def _watch(self):
        while not self.stop.wait(0.1):
            self._measure()

    def __enter__(self):
        self._measure()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._measure()

    def result(self):
        self._measure()
        return {
            "execution_seconds": round(time.perf_counter() - self.started, 3),
            "peak_process_ram_bytes": self.peak,
            "peak_process_ram_mib": round(self.peak / 1024**2, 2),
            "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
            "scope": "This Python process, from validator startup through artifact generation",
        }


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def discover(explicit, config):
    if explicit:
        location = Path(explicit).expanduser().resolve()
        if not location.is_file():
            raise FileNotFoundError(str(location))
        return location, [str(location)]
    configured = (ROOT / config["dataset_path"]).resolve()
    candidates = []
    for base in (ROOT / "data" / "raw", ROOT):
        for file in base.rglob("*"):
            if ".venv" in file.parts or "reports" in file.parts:
                continue
            if file.suffix.lower() in {".csv", ".zip"} and file.is_file():
                candidates.append(file.resolve())
    candidates = list(dict.fromkeys(candidates))
    exact = [
        file for file in candidates if file.name == config["expected_filename"]
    ]
    if len(exact) == 1:
        return exact[0], list(map(str, candidates))
    if configured.is_file():
        return configured, list(map(str, candidates + [configured]))
    if len(candidates) == 1:
        return candidates[0], list(map(str, candidates))
    if not candidates:
        raise FileNotFoundError(
            str(ROOT / "data" / "raw" / config["expected_filename"])
        )
    raise ValueError(
        "Multiple dataset candidates. Select one using --dataset: "
        + repr(list(map(str, candidates)))
    )


@contextmanager
def open_dataset(path, evidence):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield handle
        return
    if path.suffix.lower() != ".zip":
        raise ValueError("Supported formats are CSV and ZIP.")
    with ZipFile(path) as archive:
        entries = archive.infolist()
        evidence["zip"] = {
            "entries": [
                {
                    "name": e.filename,
                    "compressed_bytes": e.compress_size,
                    "uncompressed_bytes": e.file_size,
                }
                for e in entries
            ],
            "compressed_member_bytes": sum(e.compress_size for e in entries),
            "uncompressed_member_bytes": sum(e.file_size for e in entries),
            "disk_free_bytes": shutil.disk_usage(path.parent).free,
            "extraction": "Streaming read; no extraction or extra raw copy",
        }
        bad = archive.testzip()
        evidence["zip"]["crc_integrity"] = (
            "PASS" if bad is None else f"FAIL: {bad}"
        )
        if bad:
            raise ValueError(f"ZIP CRC failure in {bad}")
        csv_files = [e for e in entries if e.filename.lower().endswith(".csv")]
        exact = [
            e
            for e in csv_files
            if Path(e.filename).name == "US_Accidents_March23.csv"
        ]
        selected = exact if len(exact) == 1 else csv_files
        if len(selected) != 1:
            raise ValueError("ZIP must contain a single unambiguous CSV.")
        evidence["zip"]["selected_member"] = selected[0].filename
        evidence["zip"]["enough_space_if_extracted"] = (
            shutil.disk_usage(path.parent).free >= selected[0].file_size
        )
        with archive.open(selected[0]) as binary:
            with io.TextIOWrapper(
                binary, encoding="utf-8-sig", newline=""
            ) as handle:
                yield handle


def strict_chunks(handle, size, evidence):
    """Reject short rows, surplus fields, malformed quoting and blank records."""
    csv.field_size_limit(10 * 1024**2)
    reader = csv.reader(handle, strict=True)
    columns = next(reader)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Empty or duplicate CSV header names.")
    evidence["columns"] = columns
    rows = []
    evidence["rows_read"] = 0
    for row in reader:
        if len(row) != len(columns):
            raise ValueError(
                f"CSV record {evidence['rows_read'] + 2}, physical line {reader.line_num}: "
                f"{len(row)} fields; expected {len(columns)}."
            )
        rows.append(row)
        evidence["rows_read"] += 1
        if len(rows) == size:
            yield pd.DataFrame(rows, columns=columns)
            rows = []
    if rows:
        yield pd.DataFrame(rows, columns=columns)
    evidence["physical_lines"] = reader.line_num


def new_stat():
    return {
        "empty": 0,
        "pandas_na_token": 0,
        "whitespace": 0,
        "sentinels": Counter(),
        "numeric_ok": 0,
        "non_integer": 0,
        "numeric_invalid": 0,
        "minimum": None,
        "maximum": None,
        "boolean_invalid": 0,
        "date_invalid": 0,
        "date_min": None,
        "date_max": None,
        "values": Counter(),
        "cardinality_capped": False,
    }


def update_dates(stat, dates):
    valid = dates.dropna()
    if not valid.empty:
        low, high = valid.min().isoformat(), valid.max().isoformat()
        stat["date_min"] = min(stat["date_min"] or low, low)
        stat["date_max"] = max(stat["date_max"] or high, high)


def update_columns(frame, stats, limit):
    parsed = {}
    for column in frame:
        stat = stats[column]
        values = frame[column]
        frequencies = values.value_counts().to_dict()
        stat["empty"] += frequencies.get("", 0)
        stat["pandas_na_token"] += sum(
            frequencies.get(token, 0) for token in NA_TOKENS
        )
        for value, count in frequencies.items():
            if value and value.isspace():
                stat["whitespace"] += count
            if value and value not in NA_TOKENS:
                if value.strip().lower() in SENTINELS:
                    stat["sentinels"][value] += count
        present = {
            value: count
            for value, count in frequencies.items()
            if value and value not in NA_TOKENS
        }
        if not stat["cardinality_capped"]:
            stat["values"].update(present)
            if len(stat["values"]) > limit:
                stat["values"].clear()
                stat["cardinality_capped"] = True
        if column in NUMERIC:
            numbers = pd.to_numeric(np.array(list(present)), errors="coerce")
            weights = np.array(list(present.values()), dtype=np.int64)
            stat["numeric_invalid"] += int(weights[pd.isna(numbers)].sum())
            valid = np.isfinite(numbers)
            finite = numbers[valid]
            stat["numeric_ok"] += int(weights[valid].sum())
            stat["non_integer"] += int(weights[valid][finite % 1 != 0].sum())
            if len(finite):
                low, high = float(finite.min()), float(finite.max())
                stat["minimum"] = min(
                    stat["minimum"] if stat["minimum"] is not None else low,
                    low,
                )
                stat["maximum"] = max(
                    stat["maximum"] if stat["maximum"] is not None else high,
                    high,
                )
        if column in BOOLEAN:
            stat["boolean_invalid"] += int(
                sum(
                    count
                    for value, count in present.items()
                    if value not in {"True", "False"}
                )
            )
        if column in DATETIMES:
            empty, token = values.eq(""), values.isin(NA_TOKENS)
            dates = pd.to_datetime(
                values.mask(empty | token), format="mixed", errors="coerce"
            )
            stat["date_invalid"] += int(
                (~(empty | token) & dates.isna()).sum()
            )
            update_dates(stat, dates)
            parsed[column] = dates
    return parsed


def aggregate(counter, frame, columns):
    counter.update(
        frame.groupby(columns, dropna=False, sort=False).size().to_dict()
    )


def counter_rows(counter, names):
    rows = []
    for key, count in sorted(counter.items(), key=lambda item: str(item[0])):
        keys = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(names, keys)) | {"count": int(count)})
    return rows


def candidate_audit(columns, stats):
    candidates = set(NUM_CANDIDATES + CAT_CANDIDATES + BOOLEAN[:-1])
    result = []
    for column in columns:
        stat = stats[column]
        decision, reason = AUDIT_EXCLUSIONS.get(
            column,
            (
                "CANDIDATE" if column in candidates else "REVIEW_REQUIRED",
                "Provisional event context; actual availability requires later review.",
            ),
        )
        if column in NUM_CANDIDATES[2:] + [
            "Wind_Direction",
            "Weather_Condition",
        ]:
            reason = "Candidate weather measurement; timestamp and publication delay require review."
        if (
            column in ["Country", "Turning_Loop"]
            and not stat["cardinality_capped"]
        ):
            reason += (
                f" Observed distinct nonmissing values: {len(stat['values'])}."
            )
        result.append(
            {
                "column": column,
                "decision": decision,
                "provisional_candidate": decision == "CANDIDATE",
                "reason": reason,
                "final_selection": "PENDING",
            }
        )
    return result


def logical_type(column, stat):
    if column in DATETIMES:
        return (
            "datetime"
            if stat["date_invalid"] == 0
            else "datetime_with_parse_errors"
        )
    if column in BOOLEAN:
        return (
            "boolean"
            if stat["boolean_invalid"] == 0
            else "boolean_with_invalid_tokens"
        )
    if column in NUMERIC:
        return (
            "numerical"
            if stat["numeric_invalid"] == 0
            else "numerical_with_invalid_tokens"
        )
    return {"ID": "identifier", "Description": "free_text"}.get(
        column, "categorical"
    )


def schema_and_values(columns, stats, sample, total):
    schemas, variables, missing = [], [], []
    for column in columns:
        stat = stats[column]
        count_missing = stat["empty"] + stat["pandas_na_token"]
        logical = logical_type(column, stat)
        dtype = "object (text)"
        if column in NUMERIC and stat["numeric_invalid"] == 0:
            dtype = (
                "float64" if count_missing or stat["non_integer"] else "int64"
            )
        if column in BOOLEAN and not stat["boolean_invalid"]:
            dtype = "object (nullable bool)" if count_missing else "bool"
        schemas.append(
            {
                "column": column,
                "raw_csv_type": "UTF-8 text",
                "reader_dtype": str(sample[column].dtype),
                "pandas_compatible_inferred_dtype": dtype,
                "logical_type": logical,
                "nonmissing_count": total - count_missing,
                "numeric_parse_errors": stat["numeric_invalid"],
                "boolean_invalid_tokens": stat["boolean_invalid"],
                "datetime_parse_errors": stat["date_invalid"],
                "type_evidence": "All records scanned, NA tokens excluded from type check",
            }
        )
        counts = stat["values"]
        scope = "FULL_DATASET_EXACT"
        if stat["cardinality_capped"]:
            counts = Counter(
                sample[column]
                .loc[~sample[column].isin(NA_TOKENS | {""})]
                .value_counts()
                .to_dict()
            )
            scope = "SEED42_PRIORITY_SAMPLE"
        variables.append(
            {
                "column": column,
                "logical_type": logical,
                "distinct_nonmissing_count": len(counts)
                if not stat["cardinality_capped"]
                else "NOT_MEASURED",
                "distinct_sample_count": len(counts)
                if stat["cardinality_capped"]
                else "",
                "examples_top5_json": json.dumps(
                    counts.most_common(5), ensure_ascii=False
                ),
                "examples_scope": scope,
                "minimum_full": stat["minimum"],
                "maximum_full": stat["maximum"],
                "date_min_full": stat["date_min"],
                "date_max_full": stat["date_max"],
            }
        )
        missing.append(
            {
                "column": column,
                "total_rows": total,
                "empty_string_count": stat["empty"],
                "pandas_na_literal_count": stat["pandas_na_token"],
                "pandas_default_missing_count": count_missing,
                "pandas_default_missing_percent": count_missing / total * 100,
                "whitespace_only_count": stat["whitespace"],
                "ambiguous_sentinel_count": sum(stat["sentinels"].values()),
                "ambiguous_sentinel_values_json": json.dumps(
                    stat["sentinels"], ensure_ascii=False
                ),
            }
        )
    return schemas, variables, missing


def scan(path, config, evidence):
    stats = {}
    rng = np.random.default_rng(config["random_seed"])
    sample, priorities = None, np.array([])
    totals = {
        "year": Counter(),
        "year_severity": Counter(),
        "source": Counter(),
        "source_year_severity": Counter(),
        "severity": Counter(),
    }
    splits = {
        name: {"rows": 0, "classes": Counter(), "min": None, "max": None}
        for name in config["proposed_split"]
    }
    weather = {"future": 0, "equal": 0, "past": 0, "not_comparable": 0}
    total = unassigned = 0
    with open_dataset(path, evidence) as handle:
        for chunk in strict_chunks(handle, config["chunk_size"], evidence):
            if not stats:
                required = {"Severity", "Start_Time"}
                if not required.issubset(chunk.columns):
                    raise ValueError(
                        f"Required columns absent: {required - set(chunk.columns)}"
                    )
                stats = {column: new_stat() for column in chunk}
                chunk.head(10).to_csv(
                    TABLES / "raw_sample_head10.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
            dates = update_columns(chunk, stats, config["exact_value_limit"])
            keys = rng.random(len(chunk))
            combined_keys = np.concatenate([priorities, keys])
            k = min(config["describe_sample_size"], len(combined_keys))
            keep = np.argpartition(combined_keys, k - 1)[:k]
            combined = (
                pd.concat([sample, chunk], ignore_index=True)
                if sample is not None
                else chunk
            )
            sample = combined.iloc[keep].reset_index(drop=True)
            priorities = combined_keys[keep]
            starts = dates["Start_Time"]
            years = (
                starts.dt.year.astype("Int64")
                .astype("string")
                .fillna("UNPARSEABLE_OR_MISSING")
            )
            target = chunk["Severity"].replace("", "<EMPTY>")
            totals["severity"].update(target.value_counts().to_dict())
            totals["year"].update(years.value_counts().to_dict())
            aggregate(
                totals["year_severity"],
                pd.DataFrame({"year": years, "Severity": target}),
                ["year", "Severity"],
            )
            if "Source" in chunk:
                sources = chunk["Source"].replace("", "<EMPTY>")
                totals["source"].update(sources.value_counts().to_dict())
                aggregate(
                    totals["source_year_severity"],
                    pd.DataFrame(
                        {
                            "Source": sources,
                            "year": years,
                            "Severity": target,
                        }
                    ),
                    ["Source", "year", "Severity"],
                )
            assigned = pd.Series(False, index=chunk.index)
            for name, (low, high) in config["proposed_split"].items():
                mask = starts.ge(pd.Timestamp(low)) & starts.lt(
                    pd.Timestamp(high)
                )
                assigned |= mask
                record = splits[name]
                record["rows"] += int(mask.sum())
                record["classes"].update(target[mask].value_counts().to_dict())
                valid_dates = starts[mask]
                if len(valid_dates):
                    lo, hi = (
                        valid_dates.min().isoformat(),
                        valid_dates.max().isoformat(),
                    )
                    record["min"] = min(record["min"] or lo, lo)
                    record["max"] = max(record["max"] or hi, hi)
            unassigned += int((~assigned).sum())
            if "Weather_Timestamp" in dates:
                stamp = dates["Weather_Timestamp"]
                comparable = starts.notna() & stamp.notna()
                weather["future"] += int((comparable & stamp.gt(starts)).sum())
                weather["equal"] += int((comparable & stamp.eq(starts)).sum())
                weather["past"] += int((comparable & stamp.lt(starts)).sum())
                weather["not_comparable"] += int((~comparable).sum())
            total += len(chunk)
            if total % 500_000 == 0:
                logging.info("Scanned %s records", f"{total:,}")
    if not total:
        raise ValueError("Dataset has a header but no data records.")
    evidence["rows_read"] = total
    return stats, sample, totals, splits, weather, unassigned


def complete_artifacts(
    config, path, stats, sample, totals, splits, weather, evidence, resource
):
    total = evidence["rows_read"]
    columns = evidence["columns"]
    schemas, variables, missing = schema_and_values(
        columns, stats, sample, total
    )
    audit = candidate_audit(columns, stats)
    candidates = [
        row["column"] for row in audit if row["provisional_candidate"]
    ]
    candidate_missing = [row for row in missing if row["column"] in candidates]
    raw_missing = sum(row["pandas_default_missing_count"] for row in missing)
    cmissing = sum(
        row["pandas_default_missing_count"] for row in candidate_missing
    )
    ratio = sum(
        logical_type(c, stats[c]) in ("categorical", "boolean")
        for c in candidates
    ) / len(candidates)
    for name, rows in [
        ("dataset_schema", schemas),
        ("variable_values", variables),
        ("missing_values_raw", missing),
        ("missing_values_candidates", candidate_missing),
        ("preliminary_feature_audit", audit),
    ]:
        write_table(name, rows)
    severity = [
        {"Severity": key, "count": count, "percent": 100 * count / total}
        for key, count in sorted(totals["severity"].items())
    ]
    write_table("severity_distribution", severity)
    yearly = counter_rows(totals["year"], ["year"])
    for row in yearly:
        row["percent"] = 100 * row["count"] / total
    write_table("yearly_distribution", yearly)
    write_table(
        "yearly_severity_distribution",
        counter_rows(
            totals["year_severity"],
            ["year", "Severity"],
        ),
    )
    if totals["source"]:
        source_rows = counter_rows(totals["source"], ["Source"])
        for row in source_rows:
            row["percent"] = 100 * row["count"] / total
        write_table("source_distribution", source_rows)
        write_table(
            "source_year_severity_distribution",
            counter_rows(
                totals["source_year_severity"],
                ["Source", "year", "Severity"],
            ),
        )
    temporal = []
    for name, data in splits.items():
        row = {
            "split": name,
            "rows": data["rows"],
            "percent": data["rows"] / total * 100,
            "start_inclusive": config["proposed_split"][name][0],
            "end_exclusive": config["proposed_split"][name][1],
            "observed_min": data["min"],
            "observed_max": data["max"],
            "all_four_classes": all(
                data["classes"].get(str(i), 0) for i in range(1, 5)
            ),
        }
        for i in range(1, 5):
            row[f"severity_{i}_count"] = data["classes"].get(str(i), 0)
            row[f"severity_{i}_percent"] = (
                data["classes"].get(str(i), 0) / data["rows"] * 100
                if data["rows"]
                else None
            )
        temporal.append(row)
    write_table("temporal_split_feasibility", temporal)
    numeric_cols = [
        c for c in columns if logical_type(c, stats[c]) == "numerical"
    ]
    numeric_sample = sample[numeric_cols].apply(pd.to_numeric, errors="coerce")
    describe = numeric_sample.describe()
    describe.to_csv(
        TABLES / "describe_numeric.csv",
        encoding="utf-8-sig",
        index_label="statistic",
    )
    description_note = {
        "scope": "SAMPLE",
        "rows": len(sample),
        "population_rows": total,
        "seed": config["random_seed"],
        "method": "Uniform random priorities for all rows; keep smallest 20,000 keys",
        "order": "CSV record order; deterministic given same CSV, seed and package versions",
        "full_dataset_numeric_min_max": "See variable_values.csv; describe extrema are sample extrema",
    }
    (TABLES / "describe_output.txt").write_text(
        json.dumps(description_note, ensure_ascii=False, indent=2)
        + "\n\n>>> sample_numeric.describe()\n"
        + describe.to_string()
        + "\n",
        encoding="utf-8",
    )
    raw_pct = raw_missing / (total * len(columns)) * 100
    candidate_pct = cmissing / (total * len(candidates)) * 100
    class_values = sorted(totals["severity"])
    valid_classes = set(class_values) & {"1", "2", "3", "4"}
    constraints = {
        "minimum_20000_rows": {
            "status": "PASS" if total >= 20000 else "FAIL",
            "observed": total,
        },
        "minimum_20_candidate_features": {
            "status": "PASS" if len(candidates) >= 20 else "FAIL",
            "observed": len(candidates),
            "final_feature_set": "PENDING",
        },
        "minimum_30_percent_categorical_preprocessing": {
            "status": "PASS" if ratio >= 0.3 else "FAIL",
            "observed_percent": ratio * 100,
            "denominator": "Provisional CANDIDATE columns; categorical plus boolean numerator",
            "final_feature_set": "PENDING",
        },
        "minimum_5_percent_missing": {
            "status": "PASS" if candidate_pct >= 5 else "FAIL",
            "raw_status": "PASS" if raw_pct >= 5 else "FAIL",
            "observed_candidate_percent": candidate_pct,
            "observed_raw_percent": raw_pct,
            "final_feature_set": "PENDING",
        },
        "minimum_3_classes": {
            "status": "PASS" if len(valid_classes) >= 3 else "FAIL",
            "observed": len(valid_classes),
        },
    }
    invalid_target = sum(
        count
        for key, count in totals["severity"].items()
        if key not in {"1", "2", "3", "4"}
        and key not in NA_TOKENS | {"<EMPTY>"}
    )
    counts = Counter(
        row["logical_type"] for row in schemas if row["column"] != "Severity"
    )
    status = "COMPLETE_WITH_WARNINGS"
    summary = {
        "task": "TASK-01",
        "status": status,
        "random_seed": config["random_seed"],
        "provenance": {
            "dataset_name": {
                "value": "US Accidents",
                "status": "SOURCE_REPORTED",
            },
            "dataset_author": {
                "value": "Sobhan Moosavi and collaborators",
                "status": "VERIFIED_EXTERNAL_PRIMARY",
            },
            "original_url": {
                "value": config["source_url"],
                "status": "USER_DESIGNATED",
            },
            "version": {
                "value": config["expected_version"],
                "status": "EXPECTED_NOT_AUTHENTICATED",
                "evidence": "Filename and observed coverage only; no publisher checksum provided",
            },
            "local_filename": path.name,
            "absolute_path": str(path),
            "file_format": path.suffix[1:].upper(),
            "file_size_bytes": path.stat().st_size,
            "file_size_gib": path.stat().st_size / 1024**3,
            "sha256": evidence["sha256"],
            "local_measurement_status": "VERIFIED_LOCAL",
            "total_rows": total,
            "total_columns": len(columns),
            "observed_start_date": stats["Start_Time"]["date_min"],
            "observed_end_date": stats["Start_Time"]["date_max"],
            "target": "Severity",
            "collection_methodology": {
                "value": "Streaming traffic APIs aggregate incidents from transport agencies, police, cameras and sensors.",
                "status": "SOURCE_REPORTED_SECONDARY",
            },
            "license": {
                "value": "CC BY-NC-SA 4.0, research/noncommercial academic use",
                "status": "SOURCE_REPORTED_SECONDARY_PRIMARY_CONFIRMATION_PENDING",
            },
            "sources": config["source_evidence"],
        },
        "shape": [total, len(columns)],
        "column_names": columns,
        "schema_feature_counts_excluding_target": dict(counts),
        "missing": {
            "definition": "Empty parsed CSV field OR exact pandas-default NA token",
            "raw_total_cells": total * len(columns),
            "raw_missing_cells": raw_missing,
            "raw_missing_percent": raw_pct,
            "candidate_features": candidates,
            "candidate_total_cells": total * len(candidates),
            "candidate_missing_cells": cmissing,
            "candidate_missing_percent": candidate_pct,
            "empty_field_cells": sum(s["empty"] for s in stats.values()),
            "na_literal_cells": sum(
                s["pandas_na_token"] for s in stats.values()
            ),
            "whitespace_only_cells": sum(
                s["whitespace"] for s in stats.values()
            ),
            "ambiguous_sentinel_cells": sum(
                sum(s["sentinels"].values()) for s in stats.values()
            ),
            "sentinel_handling": "Counted separately, excluded from missingness calculation",
        },
        "target": {
            "column": "Severity",
            "classes": class_values,
            "distribution": severity,
            "missing": stats["Severity"]["empty"]
            + stats["Severity"]["pandas_na_token"],
            "invalid": invalid_target,
            "meaning": "Reported traffic impact level",
        },
        "dates": {
            name: {
                "minimum": stats[name]["date_min"],
                "maximum": stats[name]["date_max"],
                "parse_errors": stats[name]["date_invalid"],
            }
            for name in DATETIMES
            if name in stats
        },
        "weather_timing": weather,
        "constraints": constraints,
        "temporal_split": temporal,
        "describe": description_note,
        "validation": evidence,
        "environment": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "isolated_venv": sys.prefix != sys.base_prefix,
        },
    }
    assert_consistency(summary, totals, temporal)
    evidence["internal_consistency"] = "PASS"
    summary["resources"] = resource.result()
    summary["generated_artifacts"] = sorted(
        [str(p.relative_to(ROOT)) for p in TABLES.glob("*") if p.is_file()]
        + [
            "reports/tasks/TASK_01_REPORT.md",
            "reports/tasks/TASK_01_SUMMARY.json",
            "reports/tasks/TASK_01_TERMINAL.txt",
            "src/01_validate_raw_dataset.py",
            "configs/project_config.json",
            "README.md",
            "requirements.txt",
            ".gitignore",
        ]
    )
    report(summary, schemas)
    show_evidence(summary)
    return summary


def assert_consistency(summary, totals, temporal):
    total = summary["shape"][0]
    for key in ("year", "year_severity", "severity"):
        assert sum(totals[key].values()) == total, key
    for key in ("source", "source_year_severity"):
        if totals[key]:
            assert sum(totals[key].values()) == total, key
    assert (
        sum(row["rows"] for row in temporal)
        + summary["validation"]["unassigned_split_rows"]
        == total
    )
    assert (
        sum(summary["weather_timing"].values()) == total
        if "Weather_Timestamp" in summary["dates"]
        else True
    )
    missing = summary["missing"]
    assert missing["raw_missing_cells"] <= missing["raw_total_cells"]
    assert (
        missing["candidate_missing_cells"] <= missing["candidate_total_cells"]
    )
    assert set(summary["missing"]["candidate_features"]).isdisjoint(
        AUDIT_EXCLUSIONS
    )


def report(summary, schemas):
    p, missing = summary["provenance"], summary["missing"]
    year = pd.read_csv(TABLES / "yearly_severity_distribution.csv")
    shares = year.pivot(
        index="year", columns="Severity", values="count"
    ).fillna(0)
    shares = shares.div(shares.sum(axis=1), axis=0) * 100
    shifts = shares.diff().abs().stack().sort_values(ascending=False).head(5)
    source_table = ""
    source_changes = "Source column absent."
    source_path = TABLES / "source_year_severity_distribution.csv"
    if source_path.exists():
        source = pd.read_csv(source_path)
        grouped = source.pivot_table(
            index="Source", columns="Severity", values="count", aggfunc="sum"
        ).fillna(0)
        source_table = (
            grouped.div(grouped.sum(axis=1), axis=0)
            .mul(100)
            .round(3)
            .to_string()
        )
        per_year = source.pivot_table(
            index=["Source", "year"],
            columns="Severity",
            values="count",
            aggfunc="sum",
            fill_value=0,
        ).sort_index()
        per_year = per_year.div(per_year.sum(axis=1), axis=0) * 100
        changes = per_year.groupby(level="Source").diff()
        source_changes = (
            changes.abs()
            .stack()
            .sort_values(ascending=False)
            .head(8)
            .to_string()
        )
    paragraphs = [
        f"Tam yerel CSV taraması {summary['shape'][0]:,} kayıt ve {summary['shape'][1]} sütun ölçtü. "
        f"Hedef Severity, dört sınıflı trafik etki düzeyidir. Geçici {len(missing['candidate_features'])} "
        f"aday sütunda doğal eksiklik %{missing['candidate_missing_percent']:.4f}. "
        "Görev çıktıları üretildi. Son durum COMPLETE_WITH_WARNINGS.",
        "Bağımsız .venv kuruldu. Seed 42, parça büyüklüğü 50.000. "
        "Mevcut iki analiz projesi incelendi ve yeni proje ayrı dizinde oluşturuldu. "
        "Klasörler kullanıcı yapısına göre kuruldu. Çalışan komut\n\n"
        "~~~powershell\n.\\.venv\\Scripts\\python.exe src\\01_validate_raw_dataset.py\n~~~",
        f"Yerel dosya {p['absolute_path']}, {p['file_size_bytes']:,} bayt "
        f"({p['file_size_gib']:.6f} GiB). SHA-256\n\n{p['sha256']}\n\n"
        f"Yerel ölçümler VERIFIED_LOCAL. Beklenen March 2023 sürümü dosya adı ve dönemle uyumlu, "
        "yayıncı checksum'u ile doğrulama PENDING. Yazar atfı 2019 birincil makaleden doğrulandı. "
        "API yöntemi ve CC BY-NC-SA 4.0 lisansı ikincil veri kartının beyanıdır. "
        "Kaggle sayfasının gövdesi okunamadı. İkincil kart eski 2021 kapsam cümlesi de içeriyor. "
        "Yerel CSV, dış kaynağın özgünlüğünü tek başına kanıtlamaz. "
        f"Ölçülen başlangıç {p['observed_start_date']}, bitiş {p['observed_end_date']}. "
        "İkincil karttaki Şubat 2016 kapsam başlangıcıyla yerel başlangıç tarihi farklıdır.\n\n"
        + "\n\n".join(
            f"[Kaynak {i + 1}]({v['url']})" for i, v in enumerate(p["sources"])
        ),
        f"Shape {summary['shape']}. Gerçek sütunlar dataset_schema.csv içinde sıralıdır. "
        "Ham CSV alanları UTF-8 metin olarak korundu. Pandas uyumlu çıkarılmış tip ve mantıksal "
        "tipler bütün satırlarla denetlendi. Hedef hariç sütun sayıları\n\n~~~json\n"
        + json.dumps(
            summary["schema_feature_counts_excluding_target"], indent=2
        )
        + "\n~~~\n\nID identifier ve Description free_text grubundadır. Severity ayrıca numerical biçimli TARGET'tır.",
        f"Tüm ham hücreler {missing['raw_total_cells']:,}, eksik hücreler "
        f"{missing['raw_missing_cells']:,}, oran %{missing['raw_missing_percent']:.6f}. "
        f"Aday hücreler {missing['candidate_total_cells']:,}, eksik hücreler "
        f"{missing['candidate_missing_cells']:,}, oran %{missing['candidate_missing_percent']:.6f}.\n\n"
        f"Boş alan {missing['empty_field_cells']:,}, pandas NA sözcüğü "
        f"{missing['na_literal_cells']:,}, yalnızca boşluk "
        f"{missing['whitespace_only_cells']:,}, belirsiz sentinel adayı "
        f"{missing['ambiguous_sentinel_cells']:,}. Boş alanlar ve NA sözcükleri toplamı "
        "pandas varsayılan eksikliği olarak tanımlandı. Belirsiz değerler ayrı sayıldı. "
        "Whitespace ve sentinel değerlerine dönüşüm uygulanmadı.",
        "Sınıf sayıları tam dosyadan hesaplandı\n\n~~~text\n"
        + pd.DataFrame(summary["target"]["distribution"]).to_string(
            index=False
        )
        + f"\n~~~\n\nEksik hedef {summary['target']['missing']}, geçersiz hedef {summary['target']['invalid']}.",
        "\n".join(
            f"- {name} — {data['status']}, ölçüm {json.dumps(data, ensure_ascii=False)}"
            for name, data in summary["constraints"].items()
        )
        + "\n\nKoşullar geçici aday küme üzerinden değerlendirildi. Nihai özellik kümesi PENDING. "
        "Hava alanlarını ham olarak saymak, olay başlangıcında hepsinin mevcut olduğunu doğrulamaz.",
        "Tüm sütunlar preliminary_feature_audit.csv içinde geçici karara sahiptir. "
        "ID kimlik, Severity hedef, Source ve Weather_Timestamp metadata olarak işaretlendi. "
        "End_Time, End_Lat, End_Lng, Distance(mi) ve Description POTENTIAL_LEAKAGE. "
        "Start_Time daha sonra türetilecek zaman özellikleri için REVIEW_REQUIRED. "
        "Hiçbir ham sütun kaldırılmadı.\n\n"
        f"Hava zamanı kaza sonrası {summary['weather_timing']['future']:,}, aynı an "
        f"{summary['weather_timing']['equal']:,}, öncesi {summary['weather_timing']['past']:,}, "
        f"karşılaştırılamayan {summary['weather_timing']['not_comparable']:,}. "
        "Yayın gecikmesi ve ilk olay bildirim zamanı ayrıca incelenmeli. "
        "Source dağılımları sağlayıcı etkisini inceleme konusu yapar.",
        "~~~text\n"
        + pd.DataFrame(summary["temporal_split"]).to_string(index=False)
        + "\n~~~\n\nTarih aralıklarının üst sınırı hariçtir. Dönemler öneridir. "
        "Fiziksel split dosyaları oluşturulmadı. Test verisi gelecekteki fit/optimizasyondan ayrı tutulacak.\n\n"
        "Yıllık en büyük ardışık sınıf payı değişimleri (mutlak yüzde puan)\n\n~~~text\n"
        + shifts.to_string()
        + "\n~~~\n\nKaynak bazında sınıf yüzdeleri\n\n~~~text\n"
        + source_table
        + "\n~~~\n\nKaynak içindeki ardışık yıllarda en büyük mutlak sınıf payı değişimleri\n\n~~~text\n"
        + source_changes
        + "\n~~~\n\nBu farklar dönem veya kaynak değişimini gösterir, nedensellik kurmaz.",
        "~~~json\n"
        + json.dumps(summary["resources"], indent=2)
        + "\n~~~\n\nRAM, Python sürecinin OS tepe çalışma kümesiyle ölçüldü. Tam tablo RAM'e yüklenmedi. "
        f"describe için {summary['describe']['rows']:,} gerçek satır, tüm dosyadaki seed 42 "
        "rastgele öncelik örneklemesiyle seçildi. Günlük, her 500.000 kayıtta ilerleme gösterir.",
        "\n".join(f"- {file}" for file in summary["generated_artifacts"]),
        "Aday sütunlar ve split dönemleri geçicidir. Zipcode metin/kod olarak korundu. "
        "Benzersiz değer sayacı 2.000 düzeyi aşan sütunlarda durduruldu. Bu sütunlarda "
        "benzersizlik NOT_MEASURED, değer örnekleri 20.000 satırlık örneklem kapsamındadır. "
        "Diğer sütunların frekansları tam dosyadan geldi. describe quantile ve standart sapması "
        "örneklem ölçümüdür. Tam dosyanın sayısal minimum/maksimumu variable_values.csv içindedir. "
        "Sütun tipleri şema anlamı ve tüm satırlardaki parse denetimine dayanır. Olay tekrarları, "
        "fiziksel geçerlilik sınırları ve model başarısı sonraki görevlerin kapsamındadır. "
        "Kaynak sürüm özgünlüğü ve birincil lisans teyidi bekliyor.",
        summary["status"] + "\n\nTASK-01 tamamlandı.",
    ]
    text = "# TASK-01 — Project Initialization & Raw Dataset Validation\n\n"
    text += "\n\n".join(
        f"## {i}. {name}\n\n{content}"
        for i, (name, content) in enumerate(zip(SECTIONS, paragraphs), 1)
    )
    (TASKS / "TASK_01_REPORT.md").write_text(text + "\n", encoding="utf-8")


def show_evidence(summary):
    print("\nREAL FIRST 10 RECORDS (all columns)")
    print(
        pd.read_csv(
            TABLES / "raw_sample_head10.csv", dtype=str, keep_default_na=False
        ).to_string(index=False)
    )
    print("\nDATASET SHAPE:", summary["shape"])
    print("\nDATA TYPES (whole-file evidence)")
    print(pd.read_csv(TABLES / "dataset_schema.csv").to_string(index=False))
    print("\nDESCRIBE (sample; details in describe_output.txt)")
    print((TABLES / "describe_output.txt").read_text(encoding="utf-8"))
    print("\nSEVERITY DISTRIBUTION")
    print(
        pd.DataFrame(summary["target"]["distribution"]).to_string(index=False)
    )
    print("\nMISSING VALUE SUMMARY (full dataset)")
    print(
        pd.read_csv(TABLES / "missing_values_raw.csv").to_string(index=False)
    )
    print_terminal_summary(summary)


def print_terminal_summary(s):
    p, missing = s["provenance"], s["missing"]
    print("\n" + "=" * 60 + "\nTASK-01 — RAW DATASET VALIDATION\n" + "=" * 60)
    print(f"Dataset file: {p['absolute_path']}")
    print(
        f"Dataset size: {p['file_size_bytes']} bytes / {p['file_size_gib']:.6f} GiB"
    )
    print(f"SHA-256: {p['sha256']}")
    print(f"Total rows: {s['shape'][0]}")
    print(f"Total columns: {s['shape'][1]}")
    print(
        f"Candidate features: {len(missing['candidate_features'])} (provisional)"
    )
    ratio = s["constraints"]["minimum_30_percent_categorical_preprocessing"][
        "observed_percent"
    ]
    print(f"Categorical / preprocessing-required feature ratio: {ratio:.6f}%")
    print(f"Raw missing percentage: {missing['raw_missing_percent']:.6f}%")
    print(
        f"Candidate missing percentage: {missing['candidate_missing_percent']:.6f}%"
    )
    print("Target: Severity")
    print(f"Target classes: {s['target']['classes']}")
    print("Class distribution:", s["target"]["distribution"])
    print("First observed date:", p["observed_start_date"])
    print("Last observed date:", p["observed_end_date"])
    print("\nACADEMIC CONSTRAINTS")
    labels = [
        "Minimum 20,000 rows",
        "Minimum 20 features",
        "Minimum 30% categorical/preprocessing",
        "Minimum 5% missingness",
        "Minimum 3 classes",
    ]
    for label, value in zip(labels, s["constraints"].values()):
        print(f"{label}: {value['status']}")
    print("\nTEMPORAL SPLIT FEASIBILITY")
    for row in s["temporal_split"]:
        print(
            f"{row['split']} rows: {row['rows']}; all four classes: {row['all_four_classes']}"
        )
    print("\nRESOURCE USAGE")
    print(f"Execution time: {s['resources']['execution_seconds']} seconds")
    print(f"Peak RAM usage: {s['resources']['peak_process_ram_mib']} MiB")
    print(f"\nFINAL STATUS: {s['status']}\n" + "=" * 60)


def failure_report(status, error, evidence, resource):
    payload = {
        "task": "TASK-01",
        "status": status,
        "error": str(error),
        "expected_location": str(
            ROOT / "data" / "raw" / "US_Accidents_March23.csv"
        ),
        "validation": evidence,
        "resources": resource.result(),
        "unproduced": "Dataset tables and describe evidence not validated for this run",
    }
    write_json(TASKS / "TASK_01_SUMMARY.json", payload)
    message = "# TASK-01 — Project Initialization & Raw Dataset Validation\n\n"
    for i, name in enumerate(SECTIONS, 1):
        content = (
            status
            if name == "Final Task Status"
            else (
                json.dumps(payload, ensure_ascii=False, indent=2)
                if i == 1
                else "PENDING — see failure evidence. No successful full-dataset claim for this run."
            )
        )
        message += f"## {i}. {name}\n\n{content}\n\n"
    (TASKS / "TASK_01_REPORT.md").write_text(message, encoding="utf-8")
    print(f"\nFINAL STATUS: {status}\n{error}")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--show-evidence", action="store_true")
    args = parser.parse_args()
    config = json.loads(
        (ROOT / "configs" / "project_config.json").read_text(encoding="utf-8")
    )
    for directory in (TABLES, TASKS):
        directory.mkdir(parents=True, exist_ok=True)
    if args.show_evidence:
        summary = json.loads(
            (TASKS / "TASK_01_SUMMARY.json").read_text(encoding="utf-8")
        )
        if summary["status"] not in ("COMPLETE", "COMPLETE_WITH_WARNINGS"):
            raise RuntimeError("No completed dataset scan available.")
        show_evidence(summary)
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evidence = {
        "started_at_local": datetime.now().astimezone().isoformat(),
        "bad_rows_skipped": 0,
        "csv_policy": "strict CSV syntax and exact field count",
    }
    with ResourceMonitor() as resource:
        try:
            path, discovered = discover(args.dataset, config)
            evidence["discovered_files"] = discovered
            evidence["disk_free_bytes"] = shutil.disk_usage(ROOT).free
            evidence["input_file_stat_before"] = {
                "bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            logging.info("Hashing raw file %s", path)
            evidence["sha256"] = sha256(path)
            stats, sample, totals, splits, weather, unassigned = scan(
                path, config, evidence
            )
            evidence["unassigned_split_rows"] = unassigned
            logging.info("Checking unchanged raw input")
            evidence["sha256_after"] = sha256(path)
            evidence["input_file_stat_after"] = {
                "bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            if evidence["sha256"] != evidence["sha256_after"] or (
                evidence["input_file_stat_before"]
                != evidence["input_file_stat_after"]
            ):
                raise RuntimeError("Raw input changed during validation.")
            evidence["raw_file_unchanged"] = "PASS"
            with (TASKS / "TASK_01_TERMINAL.txt").open(
                "w", encoding="utf-8"
            ) as capture:
                console = sys.stdout
                sys.stdout = Tee(console, capture)
                try:
                    summary = complete_artifacts(
                        config,
                        path,
                        stats,
                        sample,
                        totals,
                        splits,
                        weather,
                        evidence,
                        resource,
                    )
                finally:
                    sys.stdout = console
            write_json(TASKS / "TASK_01_SUMMARY.json", summary)
            return 0
        except FileNotFoundError as exc:
            failure_report("DATASET_NOT_FOUND", exc, evidence, resource)
        except Exception as exc:
            evidence["traceback"] = traceback.format_exc()
            failure_report("FAILED", exc, evidence, resource)
            logging.exception("Validation failed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
