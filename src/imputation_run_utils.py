"""TASK10 IO/resources. No source data rewriting or academic-truth reads."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/imputation_evaluation"
TASK = ROOT / "reports/tasks"
TABLE = ROOT / "reports/tables"
PHASE = "RECONSTRUCTION"


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    return v


def dump(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(v), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def allowed(path):
    p = str(Path(path)).replace("\\", "/").lower()
    if (
        p.endswith("academic_injection_truth.parquet")
        or p.endswith("us_accidents_march23.csv")
        or ".duckdb" in p
    ):
        raise PermissionError("Forbidden TASK10 source/truth file")
    if p.endswith(".parquet") and (
        "test_" in Path(p).name or Path(p).name == "test_raw.parquet"
    ):
        raise PermissionError("TEST content is forbidden")
    if p.endswith("_raw.parquet"):
        raise PermissionError("Raw partitions are forbidden")
    if (
        p.endswith(".parquet")
        and "/evaluation_only/" in p
        and PHASE != "EVALUATION"
    ):
        raise PermissionError(
            "Reconstruction truth is closed until all predictions are locked"
        )
    if (
        p.endswith(".parquet")
        and "validation_" in Path(p).name
        and PHASE != "DOWNSTREAM"
    ):
        raise PermissionError("VALIDATION unavailable before downstream stage")


def scope_hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        allowed(args[0])


def configure_scope(phase):
    global PHASE
    PHASE = phase
    sys.addaudithook(scope_hook)


def read_parquet(path, columns="*"):
    allowed(path)
    p = str(Path(path).as_posix()).replace("'", "''")
    with duckdb.connect() as db:
        return db.execute(
            "SELECT " + columns + " FROM read_parquet('" + p + "')"
        ).df()


def write_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.register("output_frame", frame)
        db.execute(
            "COPY output_frame TO '"
            + path.as_posix().replace("'", "''")
            + "' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        schema = db.execute("DESCRIBE output_frame").fetchall()
    return dict(
        path=path.relative_to(ROOT).as_posix(),
        rows=len(frame),
        columns=len(frame.columns),
        bytes=path.stat().st_size,
        sha256=sha(path),
        schema=[dict(name=r[0], type=r[1]) for r in schema],
    )


def monitor_class():
    spec = importlib.util.spec_from_file_location(
        "task10_resources", ROOT / "src/01_validate_raw_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ResourceMonitor


def save_table(name, frame):
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    frame.to_csv(
        TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="NOT_ESTIMABLE",
    )
    return frame
