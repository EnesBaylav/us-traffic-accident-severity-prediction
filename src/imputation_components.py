"""Reusable bounded mixed-type imputers with exact observed-cell preservation."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import BayesianRidge

try:
    from sklearn.impute import IterativeImputer
except ImportError:
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

from deterministic_preparation import NUMERICAL

PRESSURE_EPSILON = 1e-6
LOWER = np.array(
    [-90, -180, -np.inf, -np.inf, 0, PRESSURE_EPSILON, 0, 0, 0], dtype=float
)
UPPER = np.array(
    [90, 180, np.inf, np.inf, 100, np.inf, np.inf, np.inf, np.inf], dtype=float
)


def numeric_validity(values):
    values = np.asarray(values, dtype=float)
    invalid = np.zeros_like(values, dtype=bool)
    invalid[:, 0] = (values[:, 0] < -90) | (values[:, 0] > 90)
    invalid[:, 1] = (values[:, 1] < -180) | (values[:, 1] > 180)
    invalid[:, 4] = (values[:, 4] < 0) | (values[:, 4] > 100)
    invalid[:, 5] = values[:, 5] <= 0
    invalid[:, 6:] = values[:, 6:] < 0
    return invalid, ~np.isfinite(values)


class MixedImputer:
    """A1 numerical iterative single imputation; identical B0/A1 nominal modes."""

    def __init__(self, method):
        if method not in ["MVI-B0", "MVI-A1"]:
            raise ValueError("Unknown method")
        self.method = method

    def fit(self, features):
        self.feature_columns_ = features.columns.tolist()
        if len(self.feature_columns_) != 29 and not getattr(
            self, "fixture_mode", False
        ):
            raise ValueError("Expected 29 approved input features")
        forbidden = {
            "Severity",
            "ID",
            "Source",
            "raw_row_index",
            "Start_Time",
            "Weather_Timestamp",
            "Weather_Availability_Group",
        }
        if set(features) & forbidden:
            raise ValueError("Forbidden predictor")
        if not set(NUMERICAL) <= set(features):
            raise ValueError("All nine numerical predictors required")
        self.categorical_ = [c for c in features if c not in NUMERICAL]
        self.modes_, self.domains_ = {}, {}
        for c in self.categorical_:
            counts = features[c].dropna().value_counts()
            if counts.empty:
                raise ValueError("All-missing categorical feature: " + c)
            ties = counts.index[counts.eq(counts.max())].tolist()
            self.modes_[c] = sorted(
                ties, key=lambda v: (type(v).__name__, str(v))
            )[0]
            self.domains_[c] = sorted(
                features[c].dropna().unique().tolist(),
                key=lambda v: (type(v).__name__, str(v)),
            )
        values = features[NUMERICAL].to_numpy(dtype=float)
        if np.isnan(values).all(axis=0).any():
            raise ValueError(
                "All-missing numerical feature: fail explicitly, never drop"
            )
        if np.isinf(values).any():
            raise ValueError("Nonfinite observed predictor")
        self.medians_ = np.nanmedian(values, axis=0)
        self.fit_std_ = {c: float(features[c].std(ddof=1)) for c in NUMERICAL}
        self.fit_rows_ = len(features)
        self.fit_warnings_ = []
        start = time.perf_counter()
        if self.method == "MVI-A1":
            self.numeric_model_ = IterativeImputer(
                estimator=BayesianRidge(),
                initial_strategy="median",
                max_iter=10,
                tol=1e-3,
                imputation_order="ascending",
                sample_posterior=False,
                random_state=42,
                add_indicator=False,
                skip_complete=False,
                n_nearest_features=None,
                min_value=LOWER,
                max_value=UPPER,
                keep_empty_features=True,
            )
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                self.numeric_model_.fit(values)
            self.fit_warnings_ = [
                dict(category=w.category.__name__, message=str(w.message))
                for w in seen
            ]
            self.iterations_ = int(self.numeric_model_.n_iter_)
            self.convergence_status_ = (
                "NOT_CONVERGED_MAX_ITER"
                if any(
                    issubclass(w.category, ConvergenceWarning) for w in seen
                )
                else "CONVERGED_NO_WARNING"
            )
        else:
            self.iterations_ = 0
            self.convergence_status_ = "NOT_APPLICABLE_MEDIAN_MODE"
        self.numeric_fit_seconds_ = time.perf_counter() - start
        return self

    def transform(self, features):
        if list(features) != self.feature_columns_:
            raise ValueError("Feature ordering changed")
        out = features.copy(deep=True)
        values = features[NUMERICAL].to_numpy(dtype=float)
        missing = np.isnan(values)
        completed = (
            self.numeric_model_.transform(values)
            if self.method == "MVI-A1"
            else np.where(missing, self.medians_[None, :], values)
        )
        # Constraints apply only to newly imputed cells. Observations never clip.
        bounded = np.minimum(
            np.maximum(completed, LOWER[None, :]), UPPER[None, :]
        )
        completed = np.where(missing, bounded, values)
        out[NUMERICAL] = completed
        for c in self.categorical_:
            m = features[c].isna()
            if m.any():
                out.loc[m, c] = self.modes_[c]
        return out

    def parameters(self):
        return dict(
            method_id=self.method,
            fit_rows=self.fit_rows_,
            feature_columns=self.feature_columns_,
            primary_numeric_predictors=NUMERICAL,
            numeric_medians=dict(zip(NUMERICAL, self.medians_.tolist())),
            categorical_modes={
                k: (v.item() if isinstance(v, np.generic) else v)
                for k, v in self.modes_.items()
            },
            categorical_fit_domains={
                k: [v.item() if isinstance(v, np.generic) else v for v in a]
                for k, a in self.domains_.items()
            },
            fit_observed_std=self.fit_std_,
            iterations=self.iterations_,
            convergence_status=self.convergence_status_,
            warnings=self.fit_warnings_,
            pressure_imputed_lower_bound=PRESSURE_EPSILON,
            observed_policy="Preserve exactly; including suspicious 703.1 mph",
            numeric_configuration={
                k: repr(v)
                for k, v in self.numeric_model_.get_params(deep=False).items()
            }
            if self.method == "MVI-A1"
            else {"strategy": "median"},
            imputation_semantics="MICE-style deterministic single imputation, not pooled multiple imputation"
            if self.method == "MVI-A1"
            else "Numerical median and deterministic categorical/Boolean mode",
        )


def batched_transform(imputer, features, batch_size=10000):
    return pd.concat(
        [
            imputer.transform(features.iloc[i : i + batch_size])
            for i in range(0, len(features), batch_size)
        ],
        axis=0,
    )


def check_completion(before, after, imputer):
    observed_preserved = True
    for f in before:
        m = before[f].notna()
        observed_preserved &= np.array_equal(
            before.loc[m, f].to_numpy(), after.loc[m, f].to_numpy()
        )
    original_missing = before[NUMERICAL].isna().to_numpy()
    invalid, nonfinite = numeric_validity(after[NUMERICAL].to_numpy())
    bad_category = 0
    bad_boolean = 0
    for c in imputer.categorical_:
        m = before[c].isna()
        bad_category += int((~after.loc[m, c].isin(imputer.domains_[c])).sum())
        if set(imputer.domains_[c]) <= {False, True}:
            bad_boolean += int((~after.loc[m, c].isin([False, True])).sum())
    return dict(
        rows=len(before),
        observed_values_modified=0 if observed_preserved else "FAIL",
        invalid_imputed_numeric_cells=int((invalid & original_missing).sum()),
        nonfinite_imputed_numeric_cells=int(
            (nonfinite & original_missing).sum()
        ),
        invalid_imputed_categories=bad_category,
        fractional_boolean_predictions=bad_boolean,
        remaining_missing_cells=int(after.isna().values.sum()),
        imputed_numeric_cells=int(original_missing.sum()),
    )


def distribution_records(original, completed, method, scope):
    rows = []
    for c in NUMERICAL:
        observed = original[c].dropna()
        dominant = float(observed.mode().iloc[0])
        for kind, s in [
            ("OBSERVED_FIT", observed),
            ("IMPUTED_ONLY", completed.loc[original[c].isna(), c]),
            ("COMPLETED_FIT", completed[c]),
        ]:
            q = s.quantile(
                [0.05, 0.25, 0.5, 0.75, 0.95], interpolation="linear"
            )
            rows.append(
                dict(
                    method_id=method,
                    scope=scope,
                    feature=c,
                    value_group=kind,
                    count=len(s),
                    mean=float(s.mean()),
                    median=float(s.median()),
                    standard_deviation=float(s.std(ddof=1)),
                    Q05=float(q.loc[0.05]),
                    Q1=float(q.loc[0.25]),
                    Q3=float(q.loc[0.75]),
                    Q95=float(q.loc[0.95]),
                    zero_percentage=float(100 * s.eq(0).mean()),
                    observed_dominant_value=dominant,
                    dominant_value_percentage=float(
                        100 * s.eq(dominant).mean()
                    ),
                )
            )
    return rows
