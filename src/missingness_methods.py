"""Missingness diagnostics and exact count planning; never modifies input data."""

from decimal import ROUND_CEILING, Decimal

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

CAUSES = [
    "NATURAL_MISSING",
    "INVALID_TO_MISSING",
    "TIMESTAMP_MASKED",
    "INJECTED_MISSING",
]


def reconstruct(features, provenance):
    if (
        not features.index.is_unique
        or provenance.duplicated(["raw_row_index", "feature"]).any()
    ):
        raise ValueError("Provenance keys must be exclusive and unique")
    if not set(provenance.cause.unique()) <= set(CAUSES):
        raise ValueError("Unknown missing cause")
    row = features.index.get_indexer(provenance.raw_row_index)
    col = features.columns.get_indexer(provenance.feature)
    if np.any(row < 0) or np.any(col < 0):
        raise ValueError("Provenance key not in the prepared feature table")
    masks = {
        c: pd.DataFrame(False, index=features.index, columns=features.columns)
        for c in CAUSES
    }
    for c in CAUSES:
        match = provenance.cause.eq(c).to_numpy()
        masks[c].values[row[match], col[match]] = True
    masks["GUARDED"] = sum(m.astype("int8") for m in masks.values()).astype(
        bool
    )
    if not masks["GUARDED"].equals(features.isna()):
        raise ValueError(
            "Provenance does not exactly reconstruct current missingness"
        )
    return masks


def category(percentage):
    if percentage == 0:
        return "NONE"
    if percentage < 5:
        return "LOW"
    if percentage < 20:
        return "MODERATE"
    if percentage < 50:
        return "HIGH"
    if percentage < 80:
        return "VERY_HIGH"
    return "EXTREME"


def indicator_statistics(mask):
    # uint8 matrix multiplication would overflow, so count in int64.
    values = mask.to_numpy(dtype=np.int64)
    counts = pd.DataFrame(
        values.T @ values, index=mask.columns, columns=mask.columns
    )
    correlation = mask.astype(float).corr(method="pearson")
    return counts, correlation


def pattern_table(mask, partition, view, weather):
    patterns, counts = np.unique(mask.to_numpy(), axis=0, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    weather_positions = mask.columns.get_indexer(weather)
    rows = []
    for rank, i in enumerate(order, 1):
        p = patterns[i]
        rows.append(
            dict(
                partition=partition,
                view=view,
                rank=rank,
                pattern="".join("1" if v else "0" for v in p),
                missing_features=" | ".join(mask.columns[p])
                if p.any()
                else "NONE",
                missing_feature_count=int(p.sum()),
                row_count=int(counts[i]),
                percentage=100 * counts[i] / len(mask),
                all_weather_missing=bool(p[weather_positions].all()),
                feature_order="CONFIG_BASE_FEATURE_ORDER",
            )
        )
    return rows


def required_cells(existing, denominator, target_rate):
    if denominator <= 0 or not 0 <= existing <= denominator:
        raise ValueError("Invalid missingness denominator/count")
    target = Decimal(str(target_rate))
    if target < 0 or target > 1:
        raise ValueError("Invalid target fraction")
    goal = int(
        (target * Decimal(int(denominator))).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    return max(0, goal - int(existing))


def grouped_rates(natural, guarded, labels, group_name):
    labels = labels.reindex(natural.index).fillna("UNKNOWN_GROUP").astype(str)
    n = labels.value_counts().sort_index()
    nat = natural.groupby(labels).sum()
    guard = guarded.groupby(labels).sum()
    rows = []
    for group, count in n.items():
        for feature in list(natural.columns) + ["ALL_29"]:
            a = (
                int(nat.loc[group, feature])
                if feature != "ALL_29"
                else int(nat.loc[group].sum())
            )
            b = (
                int(guard.loc[group, feature])
                if feature != "ALL_29"
                else int(guard.loc[group].sum())
            )
            denominator = int(count) * (
                1 if feature != "ALL_29" else len(natural.columns)
            )
            rows.append(
                dict(
                    partition="TRAIN",
                    group_variable=group_name,
                    group_value=group,
                    feature=feature,
                    observation_count=int(count),
                    denominator_cells=denominator,
                    natural_missing_cells=a,
                    guarded_missing_cells=b,
                    natural_missing_percentage=100 * a / denominator,
                    guarded_missing_percentage=100 * b / denominator,
                    low_sample_group=bool(count < 100),
                    low_sample_reference="n<100 diagnostic only",
                )
            )
    return rows


def association(mask, labels):
    labels = labels.reindex(mask.index).fillna("UNKNOWN_GROUP").astype(str)
    if mask.nunique() < 2 or labels.nunique() < 2:
        return dict(
            cramers_v=None,
            status="UNDEFINED_CONSTANT_INDICATOR_OR_GROUP",
            expected_cells_below_5=None,
        )
    tab = pd.crosstab(labels, mask).reindex(
        columns=[False, True], fill_value=0
    )
    chi, _, _, expected = chi2_contingency(tab.to_numpy(), correction=False)
    return dict(
        cramers_v=float(
            np.sqrt(
                chi / (len(mask) * min(tab.shape[0] - 1, tab.shape[1] - 1))
            )
        ),
        status="DESCRIPTIVE_ASSOCIATION_ONLY",
        expected_cells_below_5=int((expected < 5).sum()),
    )
