"""Train-only linear-quantile IQR fitting and frozen threshold evaluation."""

import numpy as np
import pandas as pd

from deterministic_preparation import NUMERICAL, UNITS


def finite(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def distribution(frame, scope):
    rows = []
    for feature in NUMERICAL:
        s = finite(frame[feature]).dropna()
        q = s.quantile([0.25, 0.5, 0.75], interpolation="linear")
        rows.append(
            dict(
                feature=feature,
                scope=scope,
                unit=UNITS[feature],
                total_rows=len(frame),
                valid_observations=len(s),
                missing_observations=len(frame) - len(s),
                mean=s.mean(),
                standard_deviation=s.std(ddof=1),
                minimum=s.min(),
                maximum=s.max(),
                Q1=q.loc[0.25],
                median=q.loc[0.5],
                Q3=q.loc[0.75],
                skewness=s.skew(),
                kurtosis=s.kurt(),
                zero_count=int(s.eq(0).sum()),
                zero_percentage_among_observed=100 * s.eq(0).mean(),
                moment_definition="pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1",
            )
        )
    return pd.DataFrame(rows)


def fit_iqr(train):
    thresholds = {}
    for feature in NUMERICAL:
        s = finite(train[feature]).dropna()
        q1, median, q3 = s.quantile([0.25, 0.5, 0.75], interpolation="linear")
        iqr = q3 - q1
        thresholds[feature] = dict(
            Q1=float(q1),
            median=float(median),
            Q3=float(q3),
            IQR=float(iqr),
            lower_fence=float(q1 - 1.5 * iqr),
            upper_fence=float(q3 + 1.5 * iqr),
            fit_partition="TRAIN",
            fit_view="GUARDED_TRAIN_VIEW",
            interpolation="linear",
        )
    return thresholds


def evaluate_iqr(frame, thresholds, partition):
    rows, flags = [], pd.DataFrame(False, index=frame.index, columns=NUMERICAL)
    for feature in NUMERICAL:
        t = thresholds[feature]
        s = finite(frame[feature])
        lower, upper = s.lt(t["lower_fence"]), s.gt(t["upper_fence"])
        flag = (lower | upper) & s.notna()
        flags[feature] = flag
        n = int(s.notna().sum())
        zero = bool(np.isfinite(t["IQR"]) and t["IQR"] == 0)
        rows.append(
            dict(
                feature=feature,
                partition=partition,
                unit=UNITS[feature],
                nonmissing_count=n,
                missing_count=len(frame) - n,
                **t,
                lower_outlier_count=int(lower.sum()),
                upper_outlier_count=int(upper.sum()),
                total_outlier_count=int(flag.sum()),
                outlier_percentage_among_observed=100 * flag.sum() / n
                if n
                else np.nan,
                outlier_percentage_among_all_rows=100 * flag.mean(),
                iqr_zero=zero,
                interpretation="Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity"
                if zero
                else "No estimable train thresholds"
                if not np.isfinite(t["IQR"])
                else "Coordinate distribution tails do not establish physical invalidity"
                if feature in ["Start_Lat", "Start_Lng"]
                else "Statistical tail under fixed training fences; validity and availability remain separate",
                decision="KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL",
            )
        )
    counts = flags.sum(axis=1)
    aggregate = dict(
        partition=partition,
        total_statistical_outlier_cells=int(flags.to_numpy().sum()),
        unique_rows_with_outliers=int(counts.gt(0).sum()),
        rows_with_multiple_outlier_cells=int(counts.gt(1).sum()),
        removed_outlier_rows=0,
    )
    return pd.DataFrame(rows), flags, aggregate
