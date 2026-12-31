"""Stage-aware preprocessing with explicit fit membership and no classifier."""

import copy
import hashlib
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

import feature_engineering_io as io
from deterministic_preparation import NUMERICAL, prepare
from feature_transformers import (
    BOOLEAN,
    TEMPORAL,
    WEATHER,
    FeatureRepresentation,
    IndependentNoWeatherImputer,
    binary,
    temporal_features,
)
from imputation_components import (
    MixedImputer,
    batched_transform,
    check_completion,
)

BASE = io.load_json(io.ROOT / "configs/feature_policy.json")["base_features"]
HELPERS = ["Hour", "DayOfWeek", "Month"]
VERSIONS = dict(
    python=platform.python_version(),
    sklearn=sklearn.__version__,
    numpy=np.__version__,
    pandas=pd.__version__,
    joblib=joblib.__version__,
    scipy=scipy.__version__,
)


def membership_sha256(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class PipelineConfig:
    feature_set: str = "PRIMARY"
    imputation: str = "MVI-B0"
    training_view: str = "ACADEMIC_INJECTED"
    representation: str = "P1_PERCEPTRON"
    scaler: str = "ROBUST_FALLBACK"
    fit_scope: str = "FULL_TRAIN"
    fold_id: str | None = None

    def __post_init__(self):
        enums = dict(
            feature_set=["PRIMARY", "NO_WEATHER"],
            imputation=["MVI-B0", "MVI-A1"],
            training_view=["ACADEMIC_INJECTED", "GUARDED_ORIGINAL"],
            representation=["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"],
            scaler=["ROBUST_FALLBACK", "STANDARD", "NONE"],
            fit_scope=["FULL_TRAIN", "FOLD_TRAIN"],
        )
        if any(
            getattr(self, k) not in allowed for k, allowed in enums.items()
        ):
            raise ValueError("Invalid pipeline config enum")
        if (self.fit_scope == "FOLD_TRAIN") != (self.fold_id is not None):
            raise ValueError("fold_id is required exactly in fold scope")
        if (self.representation == "P2_LIGHTGBM") != (self.scaler == "NONE"):
            raise ValueError(
                "LightGBM requires NONE; scale-sensitive representations require a scaler"
            )
        if self.feature_set == "NO_WEATHER" and self.imputation != "MVI-B0":
            raise ValueError(
                "No-Weather is a shared independent control, not weather A1"
            )


@dataclass(frozen=True)
class FitContext:
    fit_ids: tuple
    evaluation_ids: tuple
    source_manifest_checksum: str
    fit_scope: str
    training_view: str
    fold_id: str | None = None
    source_features_checksum: str = ""
    mask_reference: dict | None = None


@dataclass
class PreparedBatch:
    features: pd.DataFrame
    metadata: pd.DataFrame
    stage: str
    role: str
    source_view: str
    provenance: dict | None = None


@dataclass
class CompletedMixed:
    features: pd.DataFrame
    components: pd.DataFrame
    feature_set: str
    origin: str = "REAL_IMPUTED"
    provenance: dict | None = None


@dataclass
class GeneratorInput:
    features: pd.DataFrame
    target: pd.Series | None
    contract: dict
    provenance: dict


def prepare_raw_records(raw, role, policy, missing_tokens, stage="RAW"):
    """Explicit stateless adapter for in-memory raw records; never opens raw files."""
    if stage != "RAW" or not isinstance(raw, pd.DataFrame):
        raise ValueError(
            "Raw preparation is applied only once to an explicit RAW frame"
        )
    result = prepare(raw, policy, missing_tokens, role)
    return PreparedBatch(
        result.features,
        result.metadata[["Start_Time"]],
        "GUARDED",
        role,
        "GUARDED_ORIGINAL",
        dict(
            stage="DETERMINISTIC_QUALITY_AND_TIMESTAMP_GUARD",
            source="in-memory raw adapter",
            causes=result.causes,
        ),
    )


def components_to_cyclical(components):
    if list(components) != HELPERS or components.isna().any().any():
        raise ValueError(
            "Exactly three complete discrete temporal helpers required"
        )
    out = pd.DataFrame(index=components.index)
    for c, period, shift in [
        ("Hour", 24, 0),
        ("DayOfWeek", 7, 0),
        ("Month", 12, 1),
    ]:
        a = components[c].to_numpy(dtype=float)
        if not (
            np.isfinite(a).all()
            and (a == np.floor(a)).all()
            and (a >= shift).all()
            and (a < period + shift).all()
        ):
            raise ValueError("Invalid discrete temporal component: " + c)
        theta = 2 * np.pi * (components[c] - shift) / period
        out[c + "_Sin"] = np.sin(theta)
        out[c + "_Cos"] = np.cos(theta)
    return out[TEMPORAL]


class UnifiedPreprocessor:
    """Fit exactly on context.fit_ids; transform cannot learn any parameters."""

    def __init__(self, config, context):
        if not isinstance(config, PipelineConfig) or not isinstance(
            context, FitContext
        ):
            raise TypeError(
                "Explicit config and authorized fit context required"
            )
        if (config.fit_scope, config.training_view, config.fold_id) != (
            context.fit_scope,
            context.training_view,
            context.fold_id,
        ):
            raise ValueError("Config and authorized scope differ")
        if not context.fit_ids or set(context.fit_ids) & set(
            context.evaluation_ids
        ):
            raise ValueError("Empty/overlapping authorized memberships")
        self.config = config
        self.context = context
        self.base_columns = [
            c
            for c in BASE
            if config.feature_set == "PRIMARY" or c not in WEATHER
        ]
        self.fitted_ = False

    def _batch(self, batch, fitting=False):
        if not isinstance(batch, PreparedBatch):
            raise TypeError("A stage-tagged PreparedBatch is required")
        if batch.stage not in [
            "GUARDED",
            "ACADEMIC_INJECTED",
        ] or batch.source_view not in [
            "GUARDED_ORIGINAL",
            "ACADEMIC_INJECTED",
        ]:
            raise ValueError(
                "Use raw adapter or completed-mixed API for this stage"
            )
        expected_stage = (
            "GUARDED"
            if batch.source_view == "GUARDED_ORIGINAL"
            else "ACADEMIC_INJECTED"
        )
        if batch.stage != expected_stage:
            raise ValueError("Input stage and source view disagree")
        if batch.role not in [
            "TRAIN",
            "FOLD_TRAIN",
            "VALIDATION",
            "FOLD_EVALUATION",
        ]:
            raise ValueError("Unknown data role")
        if (
            batch.role in ["VALIDATION", "FOLD_EVALUATION"]
            and batch.source_view != "GUARDED_ORIGINAL"
        ):
            raise ValueError(
                "Evaluation must use real guarded records without injection"
            )
        frame, meta = batch.features, batch.metadata
        if (
            list(frame) not in [BASE, self.base_columns]
            or frame.columns.duplicated().any()
        ):
            raise ValueError(
                "Invalid schema or target/audit/derived columns in features"
            )
        if (
            not frame.index.is_unique
            or frame.index.hasnans
            or frame.index.name != "raw_row_index"
        ):
            raise ValueError(
                "Prepared real rows require unique raw_row_index linkage index"
            )
        if list(meta) != ["Start_Time"] or not meta.index.equals(frame.index):
            raise ValueError("Metadata must be aligned Start_Time only")
        selected = frame.loc[:, self.base_columns]
        for c in selected:
            v = selected[c].dropna()
            if c in NUMERICAL:
                if (
                    not pd.api.types.is_numeric_dtype(v)
                    or not np.isfinite(v.to_numpy(dtype=float)).all()
                ):
                    raise ValueError(
                        "Prepared numeric dtype/nonfinite violation: " + c
                    )
            elif c in BOOLEAN:
                if not v.isin([False, True, 0, 1]).all():
                    raise ValueError("Prepared Boolean domain violation")
            elif not v.map(lambda z: isinstance(z, str)).all():
                raise ValueError("Prepared categorical type violation")
        if fitting:
            expected_role = (
                "TRAIN"
                if self.config.fit_scope == "FULL_TRAIN"
                else "FOLD_TRAIN"
            )
            if (
                batch.role != expected_role
                or batch.source_view != self.config.training_view
            ):
                raise PermissionError(
                    "Fit rejected: validation/evaluation or wrong training view"
                )
            if tuple(frame.index) != self.context.fit_ids:
                raise PermissionError(
                    "Fit rows/order do not exactly match authorized training membership"
                )
        else:
            allowed = set(
                self.context.evaluation_ids
                if batch.role in ["VALIDATION", "FOLD_EVALUATION"]
                else self.context.fit_ids
            )
            if not set(frame.index) <= allowed:
                raise PermissionError(
                    "Transform rows outside authorized role membership"
                )
            expected_role = (
                (
                    "VALIDATION"
                    if self.config.fit_scope == "FULL_TRAIN"
                    else "FOLD_EVALUATION"
                )
                if batch.role in ["VALIDATION", "FOLD_EVALUATION"]
                else (
                    "TRAIN"
                    if self.config.fit_scope == "FULL_TRAIN"
                    else "FOLD_TRAIN"
                )
            )
            if batch.role != expected_role:
                raise PermissionError(
                    "Transform role and pipeline scope differ"
                )
        return selected

    def _ready(self):
        if not self.fitted_:
            raise RuntimeError("Cannot transform an unfitted pipeline")

    def fit(self, train_batch):
        if self.fitted_:
            raise RuntimeError(
                "Frozen pipeline cannot refit; create a fresh instance"
            )
        x = self._batch(train_batch, fitting=True)
        if self.config.feature_set == "NO_WEATHER":
            self.imputer_ = IndependentNoWeatherImputer().fit(x)
        else:
            self.imputer_ = MixedImputer(self.config.imputation).fit(x)
        completed = self._complete(x)
        t, components = temporal_features(train_batch.metadata.Start_Time)
        if not np.isfinite(t.to_numpy()).all():
            raise ValueError("Invalid recorded timestamps")
        self.representation_ = FeatureRepresentation(self.base_columns).fit(
            completed, t
        )
        self.fitted_ = True
        self.provenance_ = self._provenance(train_batch, reused=False)
        return self

    def _complete(self, x):
        completed = (
            batched_transform(self.imputer_, x)
            if self.config.feature_set == "PRIMARY"
            else self.imputer_.transform(x)
        )
        for c in x:
            observed = x[c].notna()
            if not np.array_equal(
                x.loc[observed, c].to_numpy(),
                completed.loc[observed, c].to_numpy(),
            ):
                raise ValueError("Observed values changed")
        if completed.isna().any().any():
            raise ValueError("Completion has missing values")
        if self.config.feature_set == "PRIMARY":
            audit = check_completion(x, completed, self.imputer_)
            if any(
                audit[k] != 0
                for k in [
                    "observed_values_modified",
                    "invalid_imputed_numeric_cells",
                    "nonfinite_imputed_numeric_cells",
                    "invalid_imputed_categories",
                    "fractional_boolean_predictions",
                    "remaining_missing_cells",
                ]
            ):
                raise ValueError("Imputation validity failure")
        return completed

    def _provenance(self, batch, reused):
        dates = pd.to_datetime(
            batch.metadata.Start_Time, format="mixed", errors="raise"
        )
        return dict(
            config=asdict(self.config),
            fit_rows=len(batch.features),
            fit_membership_sha256=membership_sha256(batch.features.index),
            fit_scope=self.config.fit_scope,
            fold_id=self.config.fold_id,
            fit_start=str(dates.min()),
            fit_end=str(dates.max()),
            source_view=self.config.training_view,
            source_manifest_checksum=self.context.source_manifest_checksum,
            source_features_checksum=self.context.source_features_checksum,
            fit_feature_order=self.base_columns,
            temporal_feature_order=TEMPORAL,
            categorical_vocabulary={
                c: a.tolist()
                for c, a in zip(
                    self.representation_.categorical_,
                    self.representation_.encoder_.categories_,
                )
            },
            numerical_feature_order=self.representation_.numeric_,
            versions=VERSIONS,
            components_reused_from_task11=reused,
            mask_reference=self.context.mask_reference,
            convergence=getattr(
                self.imputer_,
                "convergence_status_",
                "NOT_APPLICABLE_INDEPENDENT_MODE",
            ),
            imputer_warnings=getattr(self.imputer_, "fit_warnings_", []),
            learned_component_scope="All learned components fitted on exactly the same authorized training rows",
            lightgbm_parameter_contract=dict(
                zero_as_missing=False, use_missing=True
            ),
            unknown_embedding="Index zero is valid but not learned from known-only training data",
            provenance_features_used=False,
            target_features_used=False,
        )

    @classmethod
    def from_task11(cls, config, context, train_batch):
        if (
            config.fit_scope != "FULL_TRAIN"
            or config.training_view != "ACADEMIC_INJECTED"
        ):
            raise PermissionError(
                "Full-TRAIN artifacts cannot be reused inside fold or guarded-original fits"
            )
        obj = cls(config, context)
        obj._batch(train_batch, fitting=True)
        manifest = io.load_json(
            io.ROOT / "configs/model_representation_manifest.json"
        )
        record = manifest["branches"][config.feature_set][config.imputation]
        if (
            record["imputer"].get("source_manifest_sha256")
            != context.source_manifest_checksum
        ):
            raise PermissionError("TASK11 source manifest identity mismatch")
        meta = record["transformer"]
        if meta["fit_scope"] != "ACADEMIC_TRAIN_ONLY" or meta[
            "fit_rows"
        ] != len(context.fit_ids):
            raise PermissionError("TASK11 fit scope mismatch")
        for entry in [record["imputer"], meta]:
            if any(
                entry["library_versions"][k] != VERSIONS[k]
                for k in entry["library_versions"]
            ):
                raise ValueError("Incompatible trusted local artifact version")
            membership = entry["fit_membership"]
            if (
                io.sha(io.ROOT / membership["path"]) != membership["sha256"]
                or tuple(io.read(io.ROOT / membership["path"]).raw_row_index)
                != context.fit_ids
            ):
                raise PermissionError("TASK11 membership/order mismatch")
        obj.imputer_ = io.verified_load(record["imputer"])
        obj.representation_ = io.verified_load(record["transformer"])
        if obj.representation_.base_columns != obj.base_columns:
            raise ValueError("TASK11 feature order mismatch")
        obj.fitted_ = True
        obj.provenance_ = obj._provenance(train_batch, reused=True)
        obj.provenance_["component_references"] = dict(
            imputer=record["imputer"], representation=record["transformer"]
        )
        return obj

    def transform_mixed_type(self, batch):
        self._ready()
        x = self._batch(batch)
        completed = self._complete(x)
        _, components = temporal_features(batch.metadata.Start_Time)
        result = CompletedMixed(
            completed,
            components,
            self.config.feature_set,
            "REAL_IMPUTED",
            dict(
                origin="REAL_IMPUTED_NOT_ALL_OBSERVED",
                real_membership_sha256=membership_sha256(completed.index),
                real_row_count=len(completed),
                row_linkage="Real raw_row_index retained only in frame index and immutable membership/provenance sidecars; not a generator/model feature",
                source_view=batch.source_view,
                role=batch.role,
                source_reference=batch.provenance,
                imputation_method=self.config.imputation,
                fit_membership_sha256=self.provenance_[
                    "fit_membership_sha256"
                ],
            ),
        )
        self._validate_completed(result)
        return result

    def _validate_completed(self, mixed):
        if (
            not isinstance(mixed, CompletedMixed)
            or mixed.feature_set != self.config.feature_set
        ):
            raise ValueError("Wrong completed mixed-type stage/schema")
        f = mixed.features
        if (
            list(f) != self.base_columns
            or not f.index.is_unique
            or not f.index.equals(mixed.components.index)
        ):
            raise ValueError("Completed schema/order/membership mismatch")
        if f.isna().any().any():
            raise ValueError("Completed data may not contain missing values")
        if mixed.origin not in [
            "REAL_IMPUTED",
            "SYNTHETIC",
            "SYNTHETIC_FIXTURE",
        ]:
            raise ValueError("Explicit real/synthetic provenance required")
        components_to_cyclical(mixed.components)
        n = f[self.representation_.numeric_].to_numpy(dtype=float)
        if not np.isfinite(n).all():
            raise ValueError("Nonfinite completed numerical values")
        binary(f[self.representation_.boolean_])
        for c in self.representation_.categorical_:
            if not f[c].map(lambda v: isinstance(v, str)).all():
                raise ValueError("Invalid completed nominal values")
        if mixed.origin.startswith("SYNTHETIC"):
            if f.index.name == "raw_row_index" or not all(
                isinstance(v, str) for v in f.index
            ):
                raise ValueError(
                    "Synthetic records cannot impersonate original raw_row_index"
                )
            if (
                not mixed.provenance
                or mixed.provenance.get("origin") != mixed.origin
                or mixed.provenance.get("measurement_timestamp") is not None
                or mixed.provenance.get("source_row_index") is not None
            ):
                raise ValueError(
                    "Synthetic provenance must not invent source indices or measurement timestamps"
                )
            for c, domain in self.representation_.maps_.items():
                if not f[c].isin(domain).all():
                    raise ValueError("Synthetic category outside TRAIN domain")
            checks = dict(
                Start_Lat=(-90, 90),
                Start_Lng=(-180, 180),
                **{
                    "Humidity(%)": (0, 100),
                    "Pressure(in)": (1e-6, np.inf),
                    "Visibility(mi)": (0, np.inf),
                    "Wind_Speed(mph)": (0, np.inf),
                    "Precipitation(in)": (0, np.inf),
                },
            )
            for c, (lo, hi) in checks.items():
                if c in f and not f[c].between(lo, hi).all():
                    raise ValueError(
                        "Synthetic physical validity failure: " + c
                    )

    def transform_completed_mixed_type(
        self, mixed, representation=None, scaler=None
    ):
        self._ready()
        self._validate_completed(mixed)
        kind = representation or self.config.representation
        scaling = (
            ("NONE" if kind == "P2_LIGHTGBM" else self.config.scaler)
            if scaler is None
            else scaler
        )
        if (kind == "P2_LIGHTGBM") != (scaling == "NONE"):
            raise ValueError("Representation and scaling contract mismatch")
        temporal = components_to_cyclical(mixed.components)
        return self.representation_.transform(
            mixed.features, temporal, kind, scaling
        )

    def transform(self, batch, representation=None, scaler=None):
        return self.transform_completed_mixed_type(
            self.transform_mixed_type(batch), representation, scaler
        )

    def get_feature_names(self, representation=None):
        self._ready()
        kind = representation or self.config.representation
        if kind not in ["P1_PERCEPTRON", "P2_LIGHTGBM", "P3_TABNET"]:
            raise ValueError("Unknown representation")
        return list(
            self.representation_.tabnet_order_
            if kind == "P3_TABNET"
            else self.representation_.sparse_order_
        )

    def get_fit_provenance(self):
        self._ready()
        return copy.deepcopy(self.provenance_)

    def save(self, path):
        self._ready()
        path = Path(path).resolve()
        if not path.is_relative_to(io.ROOT / "data/interim/pipeline"):
            raise PermissionError(
                "New pipeline artifacts must stay in TASK12 output directory"
            )
        if path.exists() or path.with_suffix(".json").exists():
            raise FileExistsError(
                "Will not overwrite an existing pipeline artifact"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        record = dict(
            path=str(path.resolve()),
            sha256=io.sha(path),
            provenance=self.get_fit_provenance(),
        )
        io.dump(path.with_suffix(".json"), record)
        return record

    @classmethod
    def load(cls, path, expected_context):
        path = Path(path).resolve()
        if not path.is_relative_to(io.ROOT / "data/interim/pipeline"):
            raise PermissionError(
                "Only trusted local TASK12 pipeline artifacts can be loaded"
            )
        record = io.load_json(path.with_suffix(".json"))
        if io.sha(path) != record["sha256"]:
            raise ValueError("Serialized pipeline checksum mismatch")
        p = record["provenance"]
        if (
            p["fit_scope"],
            p["fold_id"],
            p["source_view"],
            p["fit_membership_sha256"],
        ) != (
            expected_context.fit_scope,
            expected_context.fold_id,
            expected_context.training_view,
            membership_sha256(expected_context.fit_ids),
        ):
            raise PermissionError(
                "Full/fold scope or membership mismatch in load"
            )
        if p["versions"] != VERSIONS:
            raise ValueError("Pipeline dependency versions changed")
        obj = joblib.load(path)
        if (
            not isinstance(obj, cls)
            or obj.get_fit_provenance() != p
            or obj.context != expected_context
        ):
            raise ValueError("Loaded object provenance/context mismatch")
        return obj

    def generator_input(self, mixed, method, target=None):
        """Build only for own real training rows, keeping targets/provenance separate."""
        self._ready()
        self._validate_completed(mixed)
        if mixed.origin != "REAL_IMPUTED" or not set(
            mixed.features.index
        ) <= set(self.context.fit_ids):
            raise PermissionError(
                "Generator learning inputs must be real authorized training rows"
            )
        if method not in ["SMOTENC", "CTGAN"]:
            raise ValueError("Unknown generator input contract")
        cats = self.representation_.categorical_
        nums = self.representation_.numeric_
        bools = self.representation_.boolean_
        frame = mixed.features[nums + cats + bools].copy()
        if method == "SMOTENC":
            scaler = (
                self.representation_.standard_
                if self.config.scaler == "STANDARD"
                else self.representation_.robust_
            )
            frame[nums] = scaler.transform(frame[nums].to_numpy(dtype=float))
        frame[bools] = binary(frame[bools])
        frame = pd.concat([frame, mixed.components], axis=1)
        if target is not None:
            if (
                not target.index.equals(frame.index)
                or not target.astype(str).isin(["1", "2", "3", "4"]).all()
            ):
                raise ValueError(
                    "Resampling/conditional target alignment/domain mismatch"
                )
            target = target.copy().rename("Severity")
        discrete = cats + bools + HELPERS
        contract = dict(
            method=method,
            input_order=list(frame),
            continuous_columns=nums,
            discrete_columns=discrete,
            categorical_indices=[frame.columns.get_loc(c) for c in discrete],
            helper_components=HELPERS,
            target_location="Separate Severity Series; CTGAN may append only in generator conditional adapter",
            numeric_units="scaled" if method == "SMOTENC" else "original",
            scaler="STANDARD"
            if self.config.scaler == "STANDARD"
            else "ROBUST_FALLBACK",
            direct_cyclical_columns=False,
            fit_scope=self.config.fit_scope,
            fold_id=self.config.fold_id,
            fit_membership_sha256=self.provenance_["fit_membership_sha256"],
            immutable_real_only_preprocessors=True,
        )
        provenance = dict(
            real_observation_provenance=mixed.provenance,
            imputed_weather_is_measurement=False,
            synthetic_row_policy="Separate SYNTHETIC ID namespace; no fake raw row index/time",
        )
        return GeneratorInput(frame, target, contract, provenance)

    def completed_from_generator(self, frame, method, origin="SYNTHETIC"):
        """Validate future outputs; no imputation, timestamp guard, or fitting."""
        self._ready()
        if method not in ["SMOTENC", "CTGAN"] or origin not in [
            "SYNTHETIC",
            "SYNTHETIC_FIXTURE",
        ]:
            raise ValueError("Invalid synthetic origin/method")
        expected = (
            self.representation_.numeric_
            + self.representation_.categorical_
            + self.representation_.boolean_
            + HELPERS
        )
        if list(frame) != expected:
            raise ValueError(
                "Synthetic generator schema mismatch; target must remain separate"
            )
        f = frame.copy()
        if method == "SMOTENC":
            scaler = (
                self.representation_.standard_
                if self.config.scaler == "STANDARD"
                else self.representation_.robust_
            )
            f[self.representation_.numeric_] = scaler.inverse_transform(
                f[self.representation_.numeric_].to_numpy(dtype=float)
            )
        mixed = CompletedMixed(
            f[self.base_columns],
            f[HELPERS],
            self.config.feature_set,
            origin,
            dict(
                origin=origin,
                source_row_index=None,
                measurement_timestamp=None,
                generator=method,
                weather_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
                fit_membership_sha256=self.provenance_[
                    "fit_membership_sha256"
                ],
            ),
        )
        self._validate_completed(mixed)
        return mixed
