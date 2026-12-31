"""TASK11 whitelisted prepared data IO and output provenance."""

import sys
from pathlib import Path

import duckdb
import joblib

import imputation_run_utils as previous

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/feature_engineering"
TASK = ROOT / "reports/tasks"
TABLE = ROOT / "reports/tables"
dump, sha, load_json = previous.dump, previous.sha, previous.load_json


def guard(path):
    p = str(path).replace("\\", "/").lower()
    if p.endswith(".csv") and "us_accidents" in p or ".duckdb" in p:
        raise PermissionError("Raw CSV/full DuckDB prohibited")
    if p.endswith(".parquet") and (
        "truth" in p
        or "/reconstruction_benchmark/" in p
        or "test" in Path(p).name
        or p.endswith("_raw.parquet")
    ):
        raise PermissionError(
            "TASK11 prohibits raw partitions, TEST and all truth"
        )


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        guard(args[0])


def configure():
    sys.addaudithook(hook)


def read(path, columns="*"):
    guard(path)
    with duckdb.connect() as c:
        safe = str(Path(path).as_posix()).replace("'", "''")
        return c.execute(
            "SELECT " + columns + " FROM read_parquet('" + safe + "')"
        ).df()


def table(name, frame):
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    frame.to_csv(
        TABLE / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
        na_rep="NOT_MEASURED",
    )
    return frame


def artifact(path):
    return dict(
        path=path.relative_to(ROOT).as_posix(),
        bytes=path.stat().st_size,
        sha256=sha(path),
    )


def save(name, value, metadata):
    path = OUT / "fitted" / (name + ".joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(value, path)
    a = dict(**artifact(path), **metadata)
    dump(path.with_suffix(".json"), a)
    return a


def verified_load(record):
    path = (ROOT / record["path"]).resolve()
    if (
        not path.is_relative_to(ROOT / "data/interim")
        or sha(path) != record["sha256"]
    ):
        raise ValueError("Untrusted/mismatched local fitted artifact")
    return joblib.load(path)


def load_pipeline(method="MVI-B0", feature_set="PRIMARY"):
    """Build on demand; trust only locally generated, hash-checked artifacts."""
    from feature_transformers import FrozenPipeline

    m = load_json(ROOT / "configs/model_representation_manifest.json")
    if method not in ["MVI-B0", "MVI-A1"] or feature_set not in [
        "PRIMARY",
        "NO_WEATHER",
    ]:
        raise ValueError("Unknown branch")
    branch = m["branches"][feature_set][method]
    return FrozenPipeline(
        verified_load(branch["imputer"]),
        verified_load(branch["transformer"]),
        primary=feature_set == "PRIMARY",
    )
