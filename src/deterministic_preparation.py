"""Stateless, target-independent quality preparation before any learned fit."""

from dataclasses import dataclass
from zoneinfo import available_timezones

import numpy as np
import pandas as pd

VERSION = "DETERMINISTIC_PREPARATION_V1"
NUMERICAL = [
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
UNITS = dict(
    zip(
        NUMERICAL,
        [
            "degrees",
            "degrees",
            "Fahrenheit",
            "Fahrenheit",
            "percent",
            "inches",
            "miles",
            "mph",
            "inches",
        ],
    )
)
CAUSES = {1: "NATURAL_MISSING", 2: "INVALID_TO_MISSING", 3: "TIMESTAMP_MASKED"}
STATES = set(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC AS GU MP PR VI UM".split()
)


@dataclass
class Prepared:
    features: pd.DataFrame
    metadata: pd.DataFrame
    raw_numeric: pd.DataFrame
    causes: pd.DataFrame
    flags: pd.DataFrame
    stages: list
    weather: dict


def prepare(raw, policy, missing_tokens, partition):
    """No thresholds fitted here. Original raw frame and target never mutate."""
    base = policy["base_features"]
    weather = policy["conditional_weather_features"]
    if len(base) != 29 or len(weather) != 9 or not raw.raw_row_index.is_unique:
        raise ValueError(
            "Expected 29 approved features, nine weather features, unique source indices"
        )
    indexed = raw.set_index("raw_row_index", drop=True)
    selected = indexed[base]
    natural = selected.isin(missing_tokens) | selected.isna()
    causes = pd.DataFrame(
        np.where(natural, 1, 0).astype("uint8"),
        index=selected.index,
        columns=base,
    )
    result = pd.DataFrame(index=selected.index)
    numeric = pd.DataFrame(index=selected.index)
    flag_rows = []
    types = {
        r["attribute_name"]: r["logical_type"]
        for r in policy["raw_attribute_policies"]
    }

    def flag(feature, mask, rule, category, reason):
        for index in selected.index[mask]:
            flag_rows.append(
                dict(
                    raw_row_index=int(index),
                    partition=partition,
                    feature=feature,
                    rule_id=rule,
                    category=category,
                    original_value=str(selected.loc[index, feature]),
                    reason=reason,
                )
            )

    def invalidate(feature, mask, rule, reason):
        mask = mask & ~natural[feature]
        flag(feature, mask, rule, "HARD_INVALID", reason)
        causes.loc[mask, feature] = 2
        result.loc[mask, feature] = np.nan if feature in NUMERICAL else pd.NA

    for feature in base:
        observed = ~natural[feature]
        values = selected[feature].mask(natural[feature], pd.NA)
        if feature in NUMERICAL:
            parsed = pd.to_numeric(values, errors="coerce").astype("float64")
            finite = parsed.notna() & np.isfinite(parsed)
            numeric[feature] = parsed.where(finite)
            result[feature] = parsed.copy()
            ordinal = NUMERICAL.index(feature) + 1
            invalid = observed & ~finite
            parse_error = observed & parsed.isna()
            invalidate(
                feature,
                invalid,
                f"N{ordinal:02d}A",
                "Unparseable or non-finite numeric; not natural missingness",
            )
            if parse_error.any():
                flag(
                    feature,
                    parse_error,
                    f"N{ordinal:02d}A_PARSE",
                    "PARSING_ERROR",
                    "Observed raw numeric token failed explicit numeric conversion",
                )
            bounds = {
                "Start_Lat": parsed.lt(-90) | parsed.gt(90),
                "Start_Lng": parsed.lt(-180) | parsed.gt(180),
                "Humidity(%)": parsed.lt(0) | parsed.gt(100),
                "Pressure(in)": parsed.le(0),
                "Visibility(mi)": parsed.lt(0),
                "Wind_Speed(mph)": parsed.lt(0),
                "Precipitation(in)": parsed.lt(0),
            }
            if feature in bounds:
                invalidate(
                    feature,
                    finite & bounds[feature],
                    f"N{ordinal:02d}B",
                    "TASK05 predeclared mathematical/physical bound; cell-level conversion only",
                )
            references = {
                "Temperature(F)": parsed.lt(-100) | parsed.gt(140),
                "Wind_Chill(F)": parsed.lt(-140) | parsed.gt(140),
                "Pressure(in)": parsed.gt(35),
                "Visibility(mi)": parsed.gt(100),
                "Wind_Speed(mph)": parsed.gt(150),
                "Precipitation(in)": parsed.gt(10),
            }
            if feature in references:
                flag(
                    feature,
                    observed & finite & references[feature],
                    f"N{ordinal:02d}S",
                    "SUSPICIOUS",
                    "TASK05 unverified diagnostic reference; retain unless timestamp guard blocks availability",
                )
        elif types[feature] == "boolean":
            result[feature] = values.map(
                {"True": True, "False": False}
            ).astype("boolean")
            invalidate(
                feature,
                observed & ~values.isin(["True", "False"]),
                "C_BOOL",
                "Explicit Boolean contract only True/False/missing; no learned encoding",
            )
        else:
            result[feature] = values.astype("string")
            if feature.endswith("Twilight") or feature == "Sunrise_Sunset":
                invalidate(
                    feature,
                    observed & ~values.isin(["Day", "Night"]),
                    "C_DAYNIGHT",
                    "Explicit Day/Night category contract",
                )
            elif feature in ["State", "Timezone"]:
                allowed = (
                    STATES if feature == "State" else available_timezones()
                )
                flag(
                    feature,
                    observed & ~values.isin(allowed),
                    "C_STATE" if feature == "State" else "C_TIMEZONE",
                    "CATEGORY_REVIEW",
                    "Unconfirmed vocabulary issue; retain original category without normalization",
                )
    result = result[base]
    stages = []

    def stage(name, count):
        stages.append(
            dict(
                partition=partition,
                stage=name,
                rows=len(raw),
                features=29,
                missing_cells=int(count),
                total_cells=len(raw) * 29,
                missing_percentage=100 * count / (len(raw) * 29),
                engineered_35_missingness="PENDING",
            )
        )

    stage("RAW_29_NATURAL", int(natural.to_numpy().sum()))
    stage("AFTER_VALIDITY", int(result.isna().to_numpy().sum()))
    start = pd.to_datetime(
        indexed.Start_Time.mask(indexed.Start_Time.isin(missing_tokens)),
        format="mixed",
        errors="coerce",
    )
    observed_at = pd.to_datetime(
        indexed.Weather_Timestamp.mask(
            indexed.Weather_Timestamp.isin(missing_tokens)
        ),
        format="mixed",
        errors="coerce",
    )
    comparable = start.notna() & observed_at.notna()
    groups = pd.Series(
        np.select(
            [
                comparable & observed_at.lt(start),
                comparable & observed_at.eq(start),
                comparable & observed_at.gt(start),
            ],
            ["BEFORE_START", "AT_START", "AFTER_START"],
            default="UNKNOWN",
        ),
        index=indexed.index,
    )
    blocked = groups.isin(["AFTER_START", "UNKNOWN"])
    already_missing = result[weather].isna()
    new_mask = result[weather].notna() & blocked.to_numpy()[:, None]
    for feature in weather:
        causes.loc[new_mask[feature], feature] = 3
        result.loc[blocked, feature] = (
            np.nan if feature in NUMERICAL else pd.NA
        )
    stage("AFTER_TIMESTAMP_GUARD", int(result.isna().to_numpy().sum()))
    weather_summary = dict(
        partition=partition,
        rows=len(raw),
        before_start_records=int(groups.eq("BEFORE_START").sum()),
        at_start_records=int(groups.eq("AT_START").sum()),
        after_start_records=int(groups.eq("AFTER_START").sum()),
        unknown_records=int(groups.eq("UNKNOWN").sum()),
        weather_cells=len(raw) * 9,
        already_missing_weather_cells=int(already_missing.to_numpy().sum()),
        natural_missing_weather_cells=int(natural[weather].to_numpy().sum()),
        invalid_weather_cells=int(causes[weather].eq(2).to_numpy().sum()),
        newly_masked_weather_cells=int(new_mask.to_numpy().sum()),
        remaining_observed_weather_cells=int(
            result[weather].notna().to_numpy().sum()
        ),
        blocked_records=int(blocked.sum()),
        already_missing_cells_in_blocked_records=int(
            already_missing.loc[blocked].to_numpy().sum()
        ),
        timestamp_semantics="Recorded naive timestamps, pandas format=mixed; no timezone conversion; publication/access time unverified",
    )
    metadata = indexed[
        ["Severity", "Start_Time", "Source", "Weather_Timestamp"]
    ].copy()
    metadata["Weather_Availability_Group"] = groups
    flags = pd.DataFrame(
        flag_rows,
        columns=[
            "raw_row_index",
            "partition",
            "feature",
            "rule_id",
            "category",
            "original_value",
            "reason",
        ],
    )
    return Prepared(
        result,
        metadata,
        numeric[NUMERICAL],
        causes,
        flags,
        stages,
        weather_summary,
    )


def provenance(prepared, partition):
    row, col = np.nonzero(prepared.causes.to_numpy())
    codes = prepared.causes.to_numpy()[row, col]
    return pd.DataFrame(
        dict(
            raw_row_index=prepared.causes.index.to_numpy()[row],
            partition=partition,
            feature=prepared.causes.columns.to_numpy()[col],
            cause=pd.Series(codes).map(CAUSES).to_numpy(),
        )
    )
