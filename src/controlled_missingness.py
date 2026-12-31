"""Deterministic eligibility, sampling and injection. No imputation or fit."""

import numpy as np
import pandas as pd

NUM_WEATHER = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Precipitation(in)",
]
ACADEMIC_ID = "INJ-A0-WORKING29-MCAR"


def eligibility(frame, metadata, flags, weather):
    eligible = frame[weather].notna().copy()
    for f in NUM_WEATHER:
        s = frame[f]
        valid = np.isfinite(s)
        if f == "Humidity(%)":
            valid &= s.between(0, 100)
        if f == "Pressure(in)":
            valid &= s.gt(0)
        if f in ["Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]:
            valid &= s.ge(0)
        eligible[f] &= valid
    allowed = metadata.Weather_Availability_Group.isin(
        ["BEFORE_START", "AT_START"]
    )
    eligible &= allowed.to_numpy()[:, None]
    for row in flags.itertuples():
        if row.feature in weather and row.raw_row_index in eligible.index:
            if row.category in [
                "HARD_INVALID",
                "SUSPICIOUS",
                "PARSING_ERROR",
                "CATEGORY_REVIEW",
            ]:
                eligible.loc[row.raw_row_index, row.feature] = False
    return eligible


def sample_cells(eligible, count, seed, weights=None):
    """Stable row-major eligible pool, SRS or weighted WOR, return key pairs."""
    eligible = eligible.sort_index()
    pool = np.flatnonzero(eligible.to_numpy().ravel())
    if count < 0 or count > len(pool):
        raise ValueError("Mask count exceeds eligible support")
    rng = np.random.Generator(np.random.PCG64(seed))
    probability = None
    if weights is not None:
        w = weights.reindex(eligible.index).to_numpy(dtype=float)
        w = w[pool // len(eligible.columns)]
        if np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("Weights must be finite and positive")
        probability = w / w.sum()
    chosen = np.sort(
        rng.choice(pool, size=count, replace=False, p=probability)
    )
    return pd.DataFrame(
        dict(
            raw_row_index=eligible.index.to_numpy()[
                chosen // len(eligible.columns)
            ],
            feature_name=eligible.columns.to_numpy()[
                chosen % len(eligible.columns)
            ],
        )
    )


def chronological_membership(metadata, fraction=0.8):
    times = pd.to_datetime(metadata.Start_Time, format="mixed", errors="raise")
    if times.isna().any():
        raise ValueError("Internal temporal split requires valid starts")
    ordered = pd.DataFrame(
        {"raw_row_index": metadata.index.to_numpy(), "time": times.to_numpy()}
    ).sort_values(["time", "raw_row_index"], kind="stable")
    boundary = ordered.time.iloc[int(np.floor(len(ordered) * fraction))]
    fit = ordered.loc[ordered.time.lt(boundary), "raw_row_index"].to_numpy()
    evaluation = ordered.loc[
        ordered.time.ge(boundary), "raw_row_index"
    ].to_numpy()
    if not len(fit) or not len(evaluation):
        raise ValueError(
            "Cannot form nonempty temporal split without splitting timestamp ties"
        )
    return fit, evaluation, boundary


def latitude_weights(latitude):
    # Clip the weight argument only; observed latitude values never change.
    return 1.0 + 4.0 * ((latitude - 20.0) / 30.0).clip(0, 1)


def scenario_keys(eligible, latitude, scenario):
    rows = []
    budgets = {}
    for i, f in enumerate(NUM_WEATHER):
        k = int(eligible[f].sum()) // 10
        budgets[f] = k
        seed = np.random.SeedSequence(
            [42, 1 if scenario == "R1_MCAR_CELL" else 2, i]
        )
        rows.append(
            sample_cells(
                eligible[[f]],
                k,
                seed,
                None
                if scenario == "R1_MCAR_CELL"
                else latitude_weights(latitude),
            )
        )
    return pd.concat(rows, ignore_index=True), budgets


def block_keys(eligible, weather, seed=None):
    complete = eligible[weather].all(axis=1)
    pool = np.sort(eligible.index[complete].to_numpy())
    count = len(pool) // 10
    seed = np.random.SeedSequence([42, 3]) if seed is None else seed
    selected = np.sort(
        np.random.Generator(np.random.PCG64(seed)).choice(
            pool, size=count, replace=False
        )
    )
    return (
        pd.DataFrame(
            dict(
                raw_row_index=np.repeat(selected, len(weather)),
                feature_name=np.tile(weather, len(selected)),
            )
        ),
        pool,
        selected,
    )


def inject(original, keys, experiment_id):
    if keys.duplicated(["raw_row_index", "feature_name"]).any():
        raise ValueError("Duplicate experimental cell keys")
    result = original.copy(deep=True)
    truth = []
    for f in keys.feature_name.unique():
        indices = keys.loc[keys.feature_name.eq(f), "raw_row_index"].to_numpy()
        observed = original.loc[indices, f]
        if observed.isna().any():
            raise ValueError("Cannot overwrite an existing missing cell")
        dtype = (
            "float64"
            if pd.api.types.is_numeric_dtype(observed.dtype)
            and not pd.api.types.is_bool_dtype(observed.dtype)
            else "string"
        )
        truth += [
            dict(
                experiment_id=experiment_id,
                raw_row_index=int(i),
                feature_name=f,
                original_observed_value=repr(float(v))
                if dtype == "float64"
                else str(v),
                data_type=dtype,
            )
            for i, v in observed.items()
        ]
        result.loc[indices, f] = np.nan
    mask = keys.copy()
    mask.insert(0, "experiment_id", experiment_id)
    mask["missingness_cause"] = "INJECTED_MISSING"
    truth = pd.DataFrame(
        truth,
        columns=[
            "experiment_id",
            "raw_row_index",
            "feature_name",
            "original_observed_value",
            "data_type",
        ],
    )
    return result, mask, truth


def validate_injection(original, masked, keys, truth, eligible):
    if not original.index.equals(masked.index) or list(original) != list(
        masked
    ):
        return False
    expected = pd.DataFrame(
        False, index=original.index, columns=original.columns
    )
    for f in keys.feature_name.unique():
        ids = keys.loc[keys.feature_name.eq(f), "raw_row_index"]
        if not eligible.loc[ids, f].all():
            return False
        expected.loc[ids, f] = True
    if not masked.isna().equals(original.isna() | expected):
        return False
    for f in original:
        keep = ~expected[f] & original[f].notna()
        if not np.array_equal(
            original.loc[keep, f].to_numpy(), masked.loc[keep, f].to_numpy()
        ):
            return False
    if (
        len(truth) != len(keys)
        or truth.duplicated(["raw_row_index", "feature_name"]).any()
    ):
        return False
    if set(
        map(tuple, truth[["raw_row_index", "feature_name"]].to_numpy())
    ) != set(map(tuple, keys[["raw_row_index", "feature_name"]].to_numpy())):
        return False
    for f in truth.feature_name.unique():
        t = truth.loc[truth.feature_name.eq(f)].set_index("raw_row_index")
        actual = original.loc[t.index, f]
        restored = (
            t.original_observed_value.astype(float)
            if t.data_type.eq("float64").all()
            else t.original_observed_value.astype(str)
        )
        if not np.array_equal(actual.to_numpy(), restored.to_numpy()):
            return False
    return True
