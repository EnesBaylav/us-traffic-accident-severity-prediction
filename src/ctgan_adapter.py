"""CTGAN adapter: fit subsampling, conditional rejection sampling, validity & replay."""

import random
import time

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN

import feature_engineering_io as io
from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from smotenc_adapter import (
    HELPERS,
    SUSPICIOUS,
    TOLERANCE,
    canonical,
    duplicate_summary,
    frame_digest,
    guard,
    hook,
    load_training_pipeline,
    read,
)
from unified_preprocessing import CompletedMixed

OUT = io.ROOT / "data/interim/synthetic/ctgan"
EXPERIMENT = "SYN-CTGAN-V1"
FIT_CAP = 30000
MAX_CANDIDATE_MULTIPLIER = 50
SCOPE_BUDGET_SECONDS = 1800.0  # 30-minute safety & compute cap per scope

CTGAN_CONFIG = dict(
    embedding_dim=128,
    generator_dim=(128, 128),
    discriminator_dim=(128, 128),
    generator_lr=0.0002,
    discriminator_lr=0.0002,
    generator_decay=1e-6,
    discriminator_decay=1e-6,
    batch_size=500,
    discriminator_steps=1,
    epochs=50,
    pac=10,
    log_frequency=True,
    enable_gpu=False,
    verbose=False,
)

PHYSICAL_BOUNDS = {
    "Start_Lat": (-90.0, 90.0),
    "Start_Lng": (-180.0, 180.0),
    "Humidity(%)": (0.0, 100.0),
    "Pressure(in)": (1e-6, np.inf),
    "Visibility(mi)": (0.0, np.inf),
    "Wind_Speed(mph)": (0.0, np.inf),
    "Precipitation(in)": (0.0, np.inf),
}


def set_all_seeds(seed=42, cpu_threads=4):
    """Control Python, NumPy, and PyTorch CPU seeds and thread count."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)


def build_ctgan_model(epochs=50, seed=42):
    """Instantiate CTGAN with fixed SYN-CTGAN-V1 CPU-only configuration."""
    cfg = dict(CTGAN_CONFIG)
    cfg["epochs"] = int(epochs)
    if cfg["batch_size"] % 2 != 0 or cfg["batch_size"] % cfg["pac"] != 0:
        raise ValueError("CTGAN batch_size must be even and divisible by pac")
    set_all_seeds(seed=seed, cpu_threads=4)
    model = CTGAN(**cfg)
    model.set_random_state(seed)
    return model, cfg


def select_ctgan_fit_subset(donors, donor_y, max_rows=FIT_CAP, seed=42):
    """Deterministic stratified-preserving CTGAN fit subsampling (<= 30,000 rows).

    Policy:
      1. Retain ALL eligible Severity 1 and Severity 4 records.
      2. Distribute remaining capacity proportionally across Severity 2 and 3
         according to their eligible class proportions.
      3. Sample without replacement using seed 42 over canonical sorted index.
    """
    if not donors.index.equals(donor_y.index):
        raise ValueError("Donor features and target index mismatch")
    if donors.index.name != "raw_row_index" or not donors.index.is_unique:
        raise ValueError("Donors must be uniquely indexed by raw_row_index")
    if SUSPICIOUS in donors.index:
        raise ValueError("Suspicious donor must be excluded prior to fit sampling")

    ordered_idx = donors.index.sort_values()
    y_ord = donor_y.loc[ordered_idx]
    eligible_counts = {
        int(c): int(n) for c, n in y_ord.value_counts().sort_index().items()
    }

    if len(donors) <= max_rows:
        chosen = ordered_idx
        fit_counts = dict(eligible_counts)
    else:
        idx_1 = ordered_idx[y_ord.eq(1)]
        idx_4 = ordered_idx[y_ord.eq(4)]
        idx_2 = ordered_idx[y_ord.eq(2)]
        idx_3 = ordered_idx[y_ord.eq(3)]
        kept_minority = len(idx_1) + len(idx_4)
        remaining = max_rows - kept_minority
        if remaining < 0:
            raise ValueError(
                "Minority eligible count exceeds CTGAN fit cap; cannot drop Severity 1/4"
            )
        maj_total = len(idx_2) + len(idx_3)
        if maj_total <= remaining:
            take_2, take_3 = len(idx_2), len(idx_3)
        else:
            take_2 = int(round(remaining * len(idx_2) / maj_total))
            take_2 = min(max(0, take_2), len(idx_2))
            take_3 = remaining - take_2
            if take_3 > len(idx_3):
                take_3 = len(idx_3)
                take_2 = min(len(idx_2), remaining - take_3)

        rng = np.random.default_rng(seed)
        samp_2 = np.sort(
            rng.choice(idx_2.to_numpy(), size=take_2, replace=False)
        )
        samp_3 = np.sort(
            rng.choice(idx_3.to_numpy(), size=take_3, replace=False)
        )
        chosen = pd.Index(
            np.sort(
                np.concatenate(
                    [idx_1.to_numpy(), samp_2, samp_3, idx_4.to_numpy()]
                )
            ),
            name="raw_row_index",
        )
        fit_counts = {
            1: int(len(idx_1)),
            2: int(len(samp_2)),
            3: int(len(samp_3)),
            4: int(len(idx_4)),
        }

    fit_x = donors.loc[chosen].copy()
    fit_y = donor_y.loc[chosen].astype("int64").copy()
    return fit_x, fit_y, eligible_counts, fit_counts


def prepare_ctgan_training_table(fit_x, fit_y, discrete_columns):
    """Build 33-column CTGAN training DataFrame (32 original-unit features + Severity)."""
    if len(fit_x.columns) != 32:
        raise ValueError("CTGAN requires exactly 32 generator input features")
    if "Severity" in fit_x.columns:
        raise ValueError("Severity must not already be in feature frame")
    table = fit_x.copy()
    for c in NUMERICAL:
        table[c] = table[c].astype("float64")
    for c in CATEGORICAL:
        table[c] = table[c].astype(str)
    for c in BOOLEAN + HELPERS:
        table[c] = table[c].astype("int64")
    table["Severity"] = fit_y.astype("int64").to_numpy()
    ctgan_discrete = list(discrete_columns) + ["Severity"]
    if len(table.columns) != 33 or len(ctgan_discrete) != 24:
        raise ValueError("CTGAN training table must have 33 columns (24 discrete)")
    return table.reset_index(drop=True), ctgan_discrete


def validate_candidates(candidates, target_class, feature_order, nominal_domains):
    """Validate conditional CTGAN candidates without clipping large violations.

    Separates wrong-class rejections from invalid-domain rejections.
    Applies <=1e-10 tolerance ONLY for floating-point roundoff at physical bounds.
    """
    if "Severity" not in candidates.columns:
        raise ValueError("CTGAN candidate frame missing Severity column")
    sev_vals = pd.to_numeric(candidates["Severity"], errors="coerce")
    wrong_class = sev_vals.isna() | (sev_vals != int(target_class))
    right_mask = ~wrong_class
    n_wrong = int(wrong_class.sum())

    if not right_mask.any():
        return (
            pd.DataFrame(columns=feature_order),
            n_wrong,
            0,
            [],
        )

    sub = candidates.loc[right_mask, feature_order].copy()
    invalid = pd.Series(False, index=sub.index)
    roundoff_corrections = []

    # 1. Numerical finite, non-null, physical bounds (with 1e-10 roundoff tolerance only)
    for c in NUMERICAL:
        vals = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
        bad_c = ~np.isfinite(vals)
        if c in PHYSICAL_BOUNDS:
            lo, hi = PHYSICAL_BOUNDS[c]
            snap_lo = (~bad_c) & (vals < lo) & (vals >= lo - TOLERANCE)
            snap_hi = (~bad_c) & (vals > hi) & (vals <= hi + TOLERANCE)
            if snap_lo.any() or snap_hi.any():
                for pos in np.flatnonzero(snap_lo | snap_hi):
                    roundoff_corrections.append(
                        dict(
                            feature=c,
                            before=float(vals[pos]),
                            after=float(lo if snap_lo[pos] else hi),
                            policy="Only absolute roundoff <=1e-10 original units; no large clipping",
                        )
                    )
                vals = vals.copy()
                vals[snap_lo] = lo
                vals[snap_hi] = hi
            bad_c |= (vals < lo) | (vals > hi)
        sub[c] = vals
        invalid |= bad_c

    # 2. Nominal category domains
    for c in CATEGORICAL:
        s = sub[c]
        bad_c = s.isna() | ~s.astype(str).isin(nominal_domains[c])
        sub[c] = s.astype(str)
        invalid |= bad_c

    # 3. Boolean 0/1 strictly
    for c in BOOLEAN:
        vals = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
        bad_c = ~np.isfinite(vals) | ~np.isin(vals, [0.0, 1.0])
        invalid |= bad_c
        sub.loc[~bad_c, c] = vals[~bad_c].astype("int64")

    # 4. Integral temporal helpers
    for c in HELPERS:
        shift = 1 if c == "Month" else 0
        period = {"Hour": 24, "DayOfWeek": 7, "Month": 12}[c]
        vals = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
        bad_c = (
            ~np.isfinite(vals)
            | (vals != np.floor(vals))
            | (vals < shift)
            | (vals >= shift + period)
        )
        invalid |= bad_c
        sub.loc[~bad_c, c] = vals[~bad_c].astype("int64")

    n_invalid = int(invalid.sum())
    valid_df = sub.loc[~invalid].copy()
    for c in BOOLEAN + HELPERS:
        valid_df[c] = valid_df[c].astype("int64")
    for c in NUMERICAL:
        valid_df[c] = valid_df[c].astype("float64")
    return valid_df, n_wrong, n_invalid, roundoff_corrections


def conditional_rejection_sample(
    sample_fn,
    target_class,
    target_count,
    feature_order,
    nominal_domains,
    max_multiplier=MAX_CANDIDATE_MULTIPLIER,
    batch_size=None,
    deadline_monotonic=None,
):
    """Bounded conditional rejection sampling for a single target Severity class.

    Never overwrites Severity, never copies real rows, never falls back to SMOTENC.
    """
    max_candidates = int(target_count) * int(max_multiplier)
    if batch_size is None:
        batch_size = min(max(int(target_count), 500), 5000)

    accepted_frames = []
    accepted_batches = []
    total_generated = 0
    total_wrong = 0
    total_invalid = 0
    total_valid = 0
    roundoff_all = []
    batch_idx = 0
    timed_out = False
    t0 = time.perf_counter()

    while total_valid < target_count and total_generated < max_candidates:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            timed_out = True
            break
        remaining_cap = max_candidates - total_generated
        need = target_count - total_valid
        # Request slightly more than remaining need to reduce round-trips while bounded
        ask = min(remaining_cap, max(batch_size, int(need * 1.5)))
        batch_idx += 1
        cand = sample_fn(ask, int(target_class))
        total_generated += len(cand)
        valid_df, n_wrong, n_invalid, r_corr = validate_candidates(
            cand, target_class, feature_order, nominal_domains
        )
        total_wrong += n_wrong
        total_invalid += n_invalid
        total_valid += len(valid_df)
        roundoff_all.extend(r_corr)
        if len(valid_df) > 0:
            accepted_frames.append(valid_df)
            accepted_batches.extend([f"B{batch_idx:04d}"] * len(valid_df))

    elapsed = time.perf_counter() - t0
    if accepted_frames:
        all_valid = pd.concat(accepted_frames, ignore_index=True)
    else:
        all_valid = pd.DataFrame(columns=feature_order)

    accepted_count = min(len(all_valid), int(target_count))
    unused_surplus = max(0, len(all_valid) - int(target_count))
    shortfall = max(0, int(target_count) - accepted_count)
    final_df = all_valid.iloc[:accepted_count].copy()
    final_batch_ids = accepted_batches[:accepted_count]
    acceptance_rate = (
        float(total_valid / total_generated) if total_generated > 0 else 0.0
    )

    stats = dict(
        target_class=int(target_class),
        requested_synthetic_rows=int(target_count),
        generated_candidate_rows=int(total_generated),
        rejected_wrong_class_rows=int(total_wrong),
        rejected_invalid_domain_rows=int(total_invalid),
        valid_candidates=int(total_valid),
        accepted_final_rows=int(accepted_count),
        unused_valid_surplus=int(unused_surplus),
        acceptance_rate=round(acceptance_rate, 6),
        budget_shortfall=int(shortfall),
        sampling_batches=int(batch_idx),
        sampling_seconds=round(elapsed, 4),
        timed_out=bool(timed_out),
        roundoff_corrections=roundoff_all,
    )
    return final_df, final_batch_ids, stats


def build_completed_mixed(pipeline, frame):
    """Wrap validated original-unit CTGAN DataFrame as CompletedMixed."""
    return CompletedMixed(
        frame[pipeline.base_columns],
        frame[HELPERS],
        pipeline.config.feature_set,
        "SYNTHETIC",
        dict(
            origin="SYNTHETIC",
            source_row_index=None,
            measurement_timestamp=None,
            generator="CTGAN",
            weather_status="SYNTHETIC_FROM_IMPUTED_TRAIN_NOT_OBSERVED",
            roundoff_tolerance=TOLERANCE,
        ),
    )


__all__ = [
    "CTGAN_CONFIG",
    "EXPERIMENT",
    "FIT_CAP",
    "HELPERS",
    "MAX_CANDIDATE_MULTIPLIER",
    "OUT",
    "PHYSICAL_BOUNDS",
    "SCOPE_BUDGET_SECONDS",
    "SUSPICIOUS",
    "TOLERANCE",
    "build_completed_mixed",
    "build_ctgan_model",
    "canonical",
    "conditional_rejection_sample",
    "duplicate_summary",
    "frame_digest",
    "guard",
    "hook",
    "load_training_pipeline",
    "prepare_ctgan_training_table",
    "read",
    "select_ctgan_fit_subset",
    "set_all_seeds",
    "validate_candidates",
]
