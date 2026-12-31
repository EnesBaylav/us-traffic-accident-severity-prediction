"""Feature-wise reconstruction errors; no mixed-unit pooled error score."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def numeric_metrics(truth, prediction, fit_std):
    y = np.asarray(truth, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if len(y) != len(p) or not len(y):
        raise ValueError("All masked truth cells must be evaluated")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite evaluation value")
    error = p - y
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    estimable = bool(np.isfinite(fit_std) and fit_std > 0)
    return dict(
        masked_cell_count=len(y),
        MAE=mae,
        RMSE=rmse,
        median_absolute_error=float(np.median(np.abs(error))),
        mean_error_bias=float(np.mean(error)),
        FIT_STD=float(fit_std),
        NMAE=mae / fit_std if estimable else np.nan,
        NRMSE=rmse / fit_std if estimable else np.nan,
        normalization_status="ESTIMABLE_FIT_OBSERVED_SAMPLE_STD"
        if estimable
        else "NOT_ESTIMABLE",
        predicted_minimum=float(p.min()),
        predicted_maximum=float(p.max()),
        nonfinite_output_count=0,
    )


def categorical_metrics(truth, prediction, fit_domain):
    y = pd.Series(truth, dtype="string")
    p = pd.Series(prediction, dtype="string")
    levels = sorted(set(y) | set(p))
    differences = {
        level: dict(
            truth_percentage=float(100 * y.eq(level).mean()),
            predicted_percentage=float(100 * p.eq(level).mean()),
            predicted_minus_truth_pp=float(
                100 * (p.eq(level).mean() - y.eq(level).mean())
            ),
        )
        for level in levels
    }
    return dict(
        masked_cell_count=len(y),
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(
            y, p, labels=levels, average="macro", zero_division=0
        ),
        observed_truth_categories=json.dumps(sorted(set(y))),
        predicted_categories=json.dumps(sorted(set(p))),
        unseen_fit_category_count=int((~y.isin(fit_domain)).sum()),
        unseen_fit_categories=json.dumps(sorted(set(y) - set(fit_domain))),
        category_distribution_differences=json.dumps(differences),
        distribution_total_variation=float(
            sum(abs(y.eq(c).mean() - p.eq(c).mean()) for c in levels) / 2
        ),
    )


def relative_improvement(baseline, advanced):
    return (
        100 * (baseline - advanced) / baseline
        if np.isfinite(baseline) and baseline != 0 and np.isfinite(advanced)
        else np.nan
    )


def summarize(numerical):
    scenario = []
    for (method, experiment), d in numerical.groupby(
        ["method_id", "experiment_id"], sort=False
    ):
        scenario.append(
            dict(
                method_id=method,
                experiment_id=experiment,
                numerical_features=len(d),
                estimable_normalized_features=int(d.NRMSE.notna().sum()),
                macro_NMAE=float(d.NMAE.mean()),
                macro_NRMSE=float(d.NRMSE.mean()),
                aggregation="Equal feature weights within scenario; no pooling of physical-unit errors",
            )
        )
    summary = pd.DataFrame(scenario)
    for method, d in summary.groupby("method_id", sort=False):
        scenario.append(
            dict(
                method_id=method,
                experiment_id="OVERALL_EQUAL_SCENARIO_WEIGHT",
                numerical_features=int(d.numerical_features.min()),
                estimable_normalized_features=int(
                    d.estimable_normalized_features.min()
                ),
                scenarios=len(d),
                macro_NMAE=float(d.macro_NMAE.mean()),
                macro_NRMSE=float(d.macro_NRMSE.mean()),
                aggregation="First equal feature means, then equal weight for each of R1/R2/R3",
            )
        )
    summary = pd.DataFrame(scenario)
    improvements = []
    for (experiment, feature), d in numerical.groupby(
        ["experiment_id", "feature"]
    ):
        b = d.loc[d.method_id.eq("MVI-B0")].iloc[0]
        a = d.loc[d.method_id.eq("MVI-A1")].iloc[0]
        improvements.append(
            dict(
                experiment_id=experiment,
                feature=feature,
                B0_MAE=b.MAE,
                A1_MAE=a.MAE,
                B0_RMSE=b.RMSE,
                A1_RMSE=a.RMSE,
                B0_NMAE=b.NMAE,
                A1_NMAE=a.NMAE,
                B0_NRMSE=b.NRMSE,
                A1_NRMSE=a.NRMSE,
                relative_MAE_improvement_percentage=relative_improvement(
                    b.MAE, a.MAE
                ),
                relative_RMSE_improvement_percentage=relative_improvement(
                    b.RMSE, a.RMSE
                ),
                improvement_direction="POSITIVE=A1_BETTER; NEGATIVE=A1_WORSE; baseline zero => NOT_ESTIMABLE",
            )
        )
    return summary, pd.DataFrame(improvements)
