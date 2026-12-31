"""TRAIN-fitted, reusable representations; no estimator/classifier training."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from deterministic_preparation import NUMERICAL

CATEGORICAL = [
    "State",
    "Timezone",
    "Wind_Direction",
    "Weather_Condition",
    "Sunrise_Sunset",
    "Civil_Twilight",
    "Nautical_Twilight",
    "Astronomical_Twilight",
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
]
TEMPORAL = [
    "Hour_Sin",
    "Hour_Cos",
    "DayOfWeek_Sin",
    "DayOfWeek_Cos",
    "Month_Sin",
    "Month_Cos",
]
WEATHER = [
    "Temperature(F)",
    "Wind_Chill(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Direction",
    "Wind_Speed(mph)",
    "Precipitation(in)",
    "Weather_Condition",
]


def temporal_features(start_times):
    """Use recorded naive timestamp components; no timezone inference/conversion."""
    parsed = pd.to_datetime(start_times, errors="coerce", format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:
        raise ValueError("Expected recorded timezone-naive timestamps")
    components = pd.DataFrame(
        {
            "Hour": parsed.dt.hour,
            "DayOfWeek": parsed.dt.dayofweek,
            "Month": parsed.dt.month,
        },
        index=start_times.index,
    )
    out = pd.DataFrame(index=start_times.index)
    for name, period, shift in [
        ("Hour", 24, 0),
        ("DayOfWeek", 7, 0),
        ("Month", 12, 1),
    ]:
        angle = 2 * np.pi * (components[name] - shift) / period
        out[name + "_Sin"] = np.sin(angle)
        out[name + "_Cos"] = np.cos(angle)
    return out[TEMPORAL], components


def binary(frame):
    if (
        frame.isna().any().any()
        or not frame.isin([False, True, 0, 1]).all().all()
    ):
        raise ValueError("Boolean values must be observed 0/1; no fractions")
    return frame.astype("uint8")


class SafeRobustScaler(BaseEstimator, TransformerMixin):
    """Median/IQR; when IQR <= 1e-12 use TRAIN population mean/std instead."""

    def __init__(self, tolerance=1e-12):
        self.tolerance = tolerance

    def fit(self, x, y=None):
        a = np.asarray(x, dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("Scaling requires finite completed TRAIN")
        self.n_features_in_ = a.shape[1]
        self.n_samples_seen_ = len(a)
        self.standard_ = StandardScaler().fit(a)
        self.robust_default_ = RobustScaler(
            quantile_range=(25, 75), unit_variance=False
        ).fit(a)
        self.q1_, self.q3_ = np.quantile(a, [0.25, 0.75], axis=0)
        self.iqr_ = self.q3_ - self.q1_
        self.fallback_ = self.iqr_ <= self.tolerance
        self.constant_ = np.ptp(a, axis=0) == 0
        self.center_ = np.where(
            self.fallback_, self.standard_.mean_, self.robust_default_.center_
        )
        self.scale_ = np.where(
            self.fallback_, self.standard_.scale_, self.iqr_
        )
        self.scale_ = np.where(self.constant_, 1.0, self.scale_)
        self.strategy_ = np.where(
            self.constant_,
            "CONSTANT_SCALE_ONE",
            np.where(self.fallback_, "STANDARD_FALLBACK", "ROBUST_IQR"),
        )
        return self

    def transform(self, x):
        a = np.asarray(x, dtype=float)
        if a.shape[1] != self.n_features_in_:
            raise ValueError("Numerical column order/shape mismatch")
        z = (a - self.center_) / self.scale_
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite scaled output")
        return z

    def inverse_transform(self, x):
        return np.asarray(x, dtype=float) * self.scale_ + self.center_


class IndependentNoWeatherImputer:
    """Independent 20-feature TRAIN median/modes; cannot consume weather."""

    def fit(self, features):
        if set(features) & set(WEATHER):
            raise ValueError("Weather forbidden in No-Weather fit")
        self.columns_ = list(features)
        self.fit_rows_ = len(features)
        self.fill_ = {}
        self.missing_counts_ = features.isna().sum().to_dict()
        for c in features:
            v = features[c].dropna()
            if v.empty:
                raise ValueError("All-missing No-Weather column: " + c)
            if c in NUMERICAL:
                self.fill_[c] = float(v.median())
            else:
                counts = v.value_counts()
                self.fill_[c] = sorted(
                    counts.index[counts.eq(counts.max())].tolist(),
                    key=lambda z: (type(z).__name__, str(z)),
                )[0]
        return self

    def transform(self, features):
        selected = features.loc[:, self.columns_].copy()
        for c, value in self.fill_.items():
            selected[c] = selected[c].fillna(value)
        if selected.isna().any().any():
            raise ValueError("No-Weather completion failed")
        return selected


class FeatureRepresentation:
    """OHE and embedding-ready IDs; scale only continuous original features."""

    def __init__(self, base_columns):
        self.base_columns = list(base_columns)

    def fit(self, completed_train, temporal_train):
        self.numeric_ = [c for c in NUMERICAL if c in self.base_columns]
        self.categorical_ = [c for c in CATEGORICAL if c in self.base_columns]
        self.boolean_ = [c for c in BOOLEAN if c in self.base_columns]
        if set(self.base_columns) != set(
            self.numeric_ + self.categorical_ + self.boolean_
        ):
            raise ValueError("Unapproved feature in representation")
        if (
            completed_train.isna().any().any()
            or temporal_train.isna().any().any()
        ):
            raise ValueError("Representation requires completed features")
        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            drop=None,
            sparse_output=True,
            dtype=np.float64,
        )
        self.encoder_.fit(completed_train[self.categorical_])
        self.standard_ = StandardScaler().fit(
            completed_train[self.numeric_].to_numpy(dtype=float)
        )
        self.robust_ = SafeRobustScaler().fit(completed_train[self.numeric_])
        self.maps_ = {
            c: {str(v): i + 1 for i, v in enumerate(values)}
            for c, values in zip(self.categorical_, self.encoder_.categories_)
        }
        self.onehot_names_ = self.encoder_.get_feature_names_out(
            self.categorical_
        ).tolist()
        self.sparse_order_ = (
            self.onehot_names_ + self.boolean_ + self.numeric_ + TEMPORAL
        )
        self.tabnet_order_ = (
            self.categorical_ + self.boolean_ + self.numeric_ + TEMPORAL
        )
        self.cat_idxs_ = list(range(len(self.categorical_)))
        self.cat_dims_ = [len(self.maps_[c]) + 1 for c in self.categorical_]
        self.fit_rows_ = len(completed_train)
        return self

    def transform(
        self, completed, temporal, representation, scaler="ROBUST_FALLBACK"
    ):
        if not completed.index.equals(temporal.index):
            raise ValueError("Temporal membership/order differs")
        if list(temporal) != TEMPORAL:
            raise ValueError("Temporal order mismatch")
        b = binary(completed[self.boolean_]).to_numpy(dtype=float)
        n = completed[self.numeric_].to_numpy(dtype=float)
        t = temporal.to_numpy(dtype=float)
        if representation != "P2_LIGHTGBM":
            if scaler not in ["STANDARD", "ROBUST_FALLBACK"]:
                raise ValueError("Unknown scaler")
            n = (
                self.standard_ if scaler == "STANDARD" else self.robust_
            ).transform(n)
        if representation == "P3_TABNET":
            cats = np.column_stack(
                [
                    completed[c]
                    .map(self.maps_[c])
                    .fillna(0)
                    .to_numpy(dtype=np.int32)
                    for c in self.categorical_
                ]
            )
            result = np.column_stack([cats, b, n, t]).astype("float64")
            for j, dim in zip(self.cat_idxs_, self.cat_dims_):
                if not (
                    (result[:, j] >= 0)
                    & (result[:, j] < dim)
                    & (result[:, j] == np.floor(result[:, j]))
                ).all():
                    raise ValueError("Embedding ID domain violation")
        elif representation in ["P1_PERCEPTRON", "P2_LIGHTGBM"]:
            encoded = self.encoder_.transform(completed[self.categorical_])
            result = sparse.hstack(
                [
                    encoded,
                    sparse.csr_matrix(b),
                    sparse.csr_matrix(n),
                    sparse.csr_matrix(t),
                ],
                format="csr",
                dtype=np.float64,
            )
            result.eliminate_zeros()
        else:
            raise ValueError("Unknown representation")
        values = result.data if sparse.issparse(result) else result
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite representation")
        return result

    def lineage(self, representation):
        if representation == "P3_TABNET":
            names = self.tabnet_order_
            source = self.tabnet_order_
            kinds = (
                ["TRAIN_CATEGORY_ID_UNKNOWN_ZERO"] * len(self.categorical_)
                + ["BOOLEAN_01"] * len(self.boolean_)
                + ["SCALED_NUMERICAL"] * len(self.numeric_)
                + ["RECORDED_TIME_CYCLICAL"] * 6
            )
        else:
            names = self.sparse_order_
            source = (
                [
                    c
                    for c, categories in zip(
                        self.categorical_, self.encoder_.categories_
                    )
                    for _ in categories
                ]
                + self.boolean_
                + self.numeric_
                + TEMPORAL
            )
            kinds = (
                ["ONE_HOT"] * len(self.onehot_names_)
                + ["BOOLEAN_01"] * len(self.boolean_)
                + [
                    "ORIGINAL_UNIT"
                    if representation == "P2_LIGHTGBM"
                    else "SCALED_NUMERICAL"
                ]
                * len(self.numeric_)
                + ["RECORDED_TIME_CYCLICAL"] * 6
            )
        return [
            dict(
                output_position=i,
                output_name=n,
                source_feature=c,
                operation=k,
                raw_origin="Start_Time" if c in TEMPORAL else c,
            )
            for i, (n, c, k) in enumerate(zip(names, source, kinds))
        ]


class FrozenPipeline:
    """On-demand transforms; explicitly lacks fit and any classifier component."""

    def __init__(self, imputer, representation, primary=True):
        self.imputer = imputer
        self.representation = representation
        self.primary = primary

    def transform(
        self,
        features,
        start_times,
        kind="P1_PERCEPTRON",
        scaler="ROBUST_FALLBACK",
    ):
        from imputation_components import batched_transform

        selected = features.loc[:, self.representation.base_columns]
        completed = (
            batched_transform(self.imputer, selected)
            if self.primary
            else self.imputer.transform(selected)
        )
        temporal, _ = temporal_features(start_times)
        return self.representation.transform(completed, temporal, kind, scaler)
