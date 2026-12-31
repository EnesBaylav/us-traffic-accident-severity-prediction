"""Frozen expanding windows; targets used only for support diagnostics."""

import numpy as np
import pandas as pd

from unified_preprocessing import membership_sha256


def design(metadata, groups):
    if not metadata.index.is_unique:
        raise ValueError("Nonunique TRAIN membership")
    parsed = pd.to_datetime(
        metadata.Start_Time, format="mixed", errors="raise"
    )
    ordered = pd.DataFrame(
        dict(raw_row_index=metadata.index, time=parsed.to_numpy())
    ).sort_values(["time", "raw_row_index"], kind="stable")
    if ordered.time.isna().any():
        raise ValueError("Missing temporal boundary timestamp")
    boundaries = [
        ordered.time.iloc[int(len(ordered) * f)] for f in [0.4, 0.6, 0.8]
    ]
    block = np.searchsorted(
        np.array(boundaries, dtype="datetime64[ns]"),
        ordered.time.to_numpy(),
        side="right",
    )
    ordered["block"] = block
    folds = []
    rows = []
    for k in [1, 2, 3]:
        fit = ordered.loc[ordered.block.lt(k), "raw_row_index"].to_numpy()
        evaluation = ordered.loc[
            ordered.block.eq(k), "raw_row_index"
        ].to_numpy()
        a = metadata.loc[fit]
        b = metadata.loc[evaluation]
        counts = {
            role: {
                str(c): int(frame.Severity.astype(str).eq(str(c)).sum())
                for c in [1, 2, 3, 4]
            }
            for role, frame in [("FIT", a), ("EVALUATION", b)]
        }
        chronology = bool(parsed.loc[fit].max() < parsed.loc[evaluation].min())
        fitgroups = set(groups.loc[groups.raw_row_index.isin(fit), "group_id"])
        evalgroups = set(
            groups.loc[groups.raw_row_index.isin(evaluation), "group_id"]
        )
        summary = dict(
            fold_id=f"FOLD_{k}",
            fit_rows=len(fit),
            evaluation_rows=len(evaluation),
            fit_start=str(parsed.loc[fit].min()),
            fit_end=str(parsed.loc[fit].max()),
            evaluation_start=str(parsed.loc[evaluation].min()),
            evaluation_end=str(parsed.loc[evaluation].max()),
            fit_class_counts=counts["FIT"],
            evaluation_class_counts=counts["EVALUATION"],
            fit_minority_support=min(counts["FIT"].values()),
            evaluation_minority_support=min(counts["EVALUATION"].values()),
            all_four_classes_present=all(
                v >= 1 for d in counts.values() for v in d.values()
            ),
            minority_support_caution=any(
                v < 20 for d in counts.values() for v in d.values()
            ),
            support_policy="Predeclared: all four classes >=1 required; <20 warns, not a performance-driven split adjustment",
            strict_chronology=chronology,
            same_timestamp_split=False,
            strict_incident_group_overlap=len(fitgroups & evalgroups),
            new_fuzzy_matching=False,
            relaxed_duplicate_risk="NOT_MEASURED",
            fit_membership_sha256=membership_sha256(fit),
            evaluation_membership_sha256=membership_sha256(evaluation),
        )
        if not chronology or summary["strict_incident_group_overlap"]:
            raise ValueError(
                "Chronology or existing strict-group overlap failure"
            )
        if not summary["all_four_classes_present"]:
            raise ValueError(
                "Four-class support insufficient; revise only under a predeclared support policy"
            )
        folds.append(
            dict(summary=summary, fit_ids=fit, evaluation_ids=evaluation)
        )
        rows.append(summary)
    return folds, rows, ordered
