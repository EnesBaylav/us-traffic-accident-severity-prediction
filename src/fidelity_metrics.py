"""Reusable synthetic fidelity & structural consistency metrics for TASK-15."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, skew, wasserstein_distance

from deterministic_preparation import NUMERICAL
from feature_transformers import BOOLEAN, CATEGORICAL
from smotenc_adapter import HELPERS, TOLERANCE

DISCRETE_ALL = CATEGORICAL + BOOLEAN + HELPERS
CORR_FEATURES = NUMERICAL + BOOLEAN  # 9 numerical + 12 Boolean (0/1) = 21 features


def _safe_skew(arr):
    if len(arr) < 3 or np.std(arr) == 0.0:
        return np.nan
    val = float(skew(arr, bias=False))
    return val if np.isfinite(val) else np.nan


def compute_numerical_fidelity(real_df, synth_df, scope, target_class, method, reference_kind="COMMON_ELIGIBLE_REAL"):
    """Compute per-feature numerical fidelity on original units with shared real STD denominator."""
    rows = []
    for feat in NUMERICAL:
        r = real_df[feat].to_numpy(dtype="float64")
        s = synth_df[feat].to_numpy(dtype="float64")
        r_std = float(np.std(r, ddof=1)) if len(r) > 1 else np.nan
        s_std = float(np.std(s, ddof=1)) if len(s) > 1 else np.nan
        ks_res = ks_2samp(r, s)
        wd_raw = float(wasserstein_distance(r, s))
        if np.isfinite(r_std) and r_std > 0.0:
            wd_norm = float(wd_raw / r_std)
            norm_status = "ESTIMABLE"
        else:
            wd_norm = np.nan
            norm_status = "NOT_ESTIMABLE"

        r_q1, r_med, r_q3 = np.percentile(r, [25, 50, 75])
        s_q1, s_med, s_q3 = np.percentile(s, [25, 50, 75])
        rows.append(
            dict(
                scope=scope,
                target_class=int(target_class),
                method=method,
                reference_kind=reference_kind,
                feature=feat,
                real_n=len(r),
                synth_n=len(s),
                real_mean=float(np.mean(r)),
                synth_mean=float(np.mean(s)),
                real_median=float(r_med),
                synth_median=float(s_med),
                real_std=r_std,
                synth_std=s_std,
                real_min=float(np.min(r)),
                synth_min=float(np.min(s)),
                real_max=float(np.max(r)),
                synth_max=float(np.max(s)),
                real_q1=float(r_q1),
                real_q3=float(r_q3),
                real_iqr=float(r_q3 - r_q1),
                synth_q1=float(s_q1),
                synth_q3=float(s_q3),
                synth_iqr=float(s_q3 - s_q1),
                real_zero_pct=float(100.0 * np.mean(r == 0.0)),
                synth_zero_pct=float(100.0 * np.mean(s == 0.0)),
                real_skew=_safe_skew(r),
                synth_skew=_safe_skew(s),
                ks_statistic=float(ks_res.statistic),
                ks_pvalue_exploratory=float(ks_res.pvalue),
                wasserstein_raw=wd_raw,
                real_std_denominator=r_std,
                wasserstein_normalized=wd_norm,
                normalization_status=norm_status,
                low_support=bool(len(r) < 50),
            )
        )
    return rows


def compute_categorical_fidelity(real_df, synth_df, scope, target_class, method, reference_kind="COMMON_ELIGIBLE_REAL"):
    """Compute TVD, JSD, coverage & Boolean rate deltas for 8 nominal + 12 Boolean + 3 discrete helpers."""
    rows = []
    for feat in DISCRETE_ALL:
        if feat in CATEGORICAL:
            kind = "NOMINAL"
            r_s = real_df[feat].astype(str)
            s_s = synth_df[feat].astype(str)
        elif feat in BOOLEAN:
            kind = "BOOLEAN"
            r_s = real_df[feat].astype("int64").astype(str)
            s_s = synth_df[feat].astype("int64").astype(str)
        else:
            kind = "TEMPORAL_HELPER"
            r_s = real_df[feat].astype("int64").astype(str)
            s_s = synth_df[feat].astype("int64").astype(str)

        p_r = r_s.value_counts(normalize=True)
        p_s = s_s.value_counts(normalize=True)
        union_cats = sorted(set(p_r.index) | set(p_s.index))
        vr = np.array([float(p_r.get(k, 0.0)) for k in union_cats], dtype="float64")
        vs = np.array([float(p_s.get(k, 0.0)) for k in union_cats], dtype="float64")
        tvd = float(0.5 * np.sum(np.abs(vr - vs)))
        jsd = float(jensenshannon(vr, vs, base=2.0))
        if not np.isfinite(jsd):
            jsd = 0.0 if tvd == 0.0 else np.nan

        real_set = set(p_r.index)
        synth_set = set(p_s.index)
        missing_real = sorted(real_set - synth_set)
        unseen_synth = sorted(synth_set - real_set)
        coverage = float(len(real_set & synth_set) / len(real_set)) if real_set else np.nan

        if kind == "BOOLEAN":
            r_true = float(p_r.get("1", 0.0))
            s_true = float(p_s.get("1", 0.0))
            true_diff = s_true - r_true
        else:
            r_true = np.nan
            s_true = np.nan
            true_diff = np.nan

        rows.append(
            dict(
                scope=scope,
                target_class=int(target_class),
                method=method,
                reference_kind=reference_kind,
                feature=feat,
                feature_kind=kind,
                real_n=len(r_s),
                synth_n=len(s_s),
                real_unique_categories=len(real_set),
                synth_unique_categories=len(synth_set),
                category_coverage=coverage,
                missing_real_categories_count=len(missing_real),
                missing_real_categories_sample=";".join(missing_real[:5]),
                unseen_same_class_synth_categories_count=len(unseen_synth),
                tvd=tvd,
                jsd=jsd,
                real_true_rate=r_true,
                synth_true_rate=s_true,
                boolean_true_rate_diff=true_diff,
                low_support=bool(len(r_s) < 50),
            )
        )
    return rows


def _corr_matrix(df, method="pearson"):
    """Compute 21x21 correlation matrix (9 numeric + 12 Boolean 0/1); constant cols stay NaN."""
    sub = df[CORR_FEATURES].copy()
    for c in CORR_FEATURES:
        sub[c] = sub[c].astype("float64")
    return sub.corr(method=method)


def compute_correlation_comparison(real_df, smotenc_df, ctgan_df, scope, target_class, corr_method="pearson"):
    """Compare SMOTENC and CTGAN correlation preservation on the EXACT same estimable pair set."""
    c_real = _corr_matrix(real_df, method=corr_method)
    c_sm = _corr_matrix(smotenc_df, method=corr_method)
    c_ct = _corr_matrix(ctgan_df, method=corr_method)

    d_sm = (c_real - c_sm).abs()
    d_ct = (c_real - c_ct).abs()

    k = len(CORR_FEATURES)
    triu = np.triu(np.ones((k, k), dtype=bool), k=1)
    est_real = np.isfinite(c_real.to_numpy())
    est_sm = np.isfinite(c_sm.to_numpy())
    est_ct = np.isfinite(c_ct.to_numpy())
    common_mask = triu & est_real & est_sm & est_ct

    const_real = [c for c in CORR_FEATURES if real_df[c].nunique(dropna=True) <= 1]
    const_sm = [c for c in CORR_FEATURES if smotenc_df[c].nunique(dropna=True) <= 1]
    const_ct = [c for c in CORR_FEATURES if ctgan_df[c].nunique(dropna=True) <= 1]

    summaries = []
    pair_rows = []
    n_pairs = int(common_mask.sum())

    for m_name, c_syn, d_mat, const_syn in [
        ("SMOTENC", c_sm, d_sm, const_sm),
        ("CTGAN_EXTENDED", c_ct, d_ct, const_ct),
    ]:
        vals = d_mat.to_numpy()[common_mask]
        if n_pairs > 0:
            mean_d = float(np.mean(vals))
            med_d = float(np.median(vals))
            max_d = float(np.max(vals))
        else:
            mean_d = med_d = max_d = np.nan

        summaries.append(
            dict(
                scope=scope,
                target_class=int(target_class),
                method=m_name,
                correlation_type=corr_method.upper(),
                estimable_common_pairs=n_pairs,
                total_possible_pairs=int(k * (k - 1) // 2),
                mean_abs_corr_diff=mean_d,
                median_abs_corr_diff=med_d,
                max_abs_corr_diff=max_d,
                constant_features_real=";".join(const_real) if const_real else "NONE",
                constant_features_synth=";".join(const_syn) if const_syn else "NONE",
                low_support=bool(len(real_df) < 50),
            )
        )

        # Collect all estimable pairwise differences for ranking Top 10 most distorted
        ii, jj = np.where(common_mask)
        method_pairs = []
        for i, j in zip(ii, jj):
            method_pairs.append(
                dict(
                    scope=scope,
                    target_class=int(target_class),
                    method=m_name,
                    correlation_type=corr_method.upper(),
                    feature_a=CORR_FEATURES[i],
                    feature_b=CORR_FEATURES[j],
                    corr_real=float(c_real.iat[i, j]),
                    corr_synth=float(c_syn.iat[i, j]),
                    abs_corr_diff=float(d_mat.iat[i, j]),
                )
            )
        method_pairs.sort(key=lambda x: x["abs_corr_diff"], reverse=True)
        for rank_idx, row in enumerate(method_pairs[:10], start=1):
            row["distortion_rank"] = rank_idx
            pair_rows.append(row)

    return summaries, pair_rows, dict(real=c_real, smotenc=c_sm, ctgan=c_ct, delta_sm=d_sm, delta_ct=d_ct)


def compute_nominal_pair_association(real_df, synth_df, col_a, col_b):
    """Joint-distribution TVD and Cramér's V difference for a meaningful categorical pair."""
    r_pair = real_df[col_a].astype(str) + "||" + real_df[col_b].astype(str)
    s_pair = synth_df[col_a].astype(str) + "||" + synth_df[col_b].astype(str)
    pr = r_pair.value_counts(normalize=True)
    ps = s_pair.value_counts(normalize=True)
    union = set(pr.index) | set(ps.index)
    joint_tvd = float(0.5 * sum(abs(float(pr.get(k, 0.0)) - float(ps.get(k, 0.0))) for k in union))

    def _cramers_v(df):
        ct = pd.crosstab(df[col_a].astype(str), df[col_b].astype(str))
        if ct.shape[0] < 2 or ct.shape[1] < 2 or ct.to_numpy().sum() == 0:
            return np.nan
        chi2 = chi2_contingency(ct, correction=False)[0]
        n = ct.to_numpy().sum()
        denom = n * (min(ct.shape) - 1)
        return float(np.sqrt(chi2 / denom)) if denom > 0 else np.nan

    vr = _cramers_v(real_df)
    vs = _cramers_v(synth_df)
    v_diff = float(abs(vr - vs)) if (np.isfinite(vr) and np.isfinite(vs)) else np.nan
    return dict(
        pair=f"{col_a}__{col_b}",
        joint_tvd=joint_tvd,
        cramers_v_real=vr,
        cramers_v_synth=vs,
        cramers_v_abs_diff=v_diff,
    )


def matched_size_subsample(df, n, seed):
    """Deterministic without-replacement subsample of n rows with SHA-256 membership digest."""
    if n > len(df):
        raise ValueError(f"Requested matched size {n} exceeds available rows {len(df)}")
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(len(df), size=int(n), replace=False))
    sub = df.iloc[pos].copy()
    ids = [str(i) for i in sub.index]
    digest = hashlib.sha256(
        json.dumps(ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return sub, digest


def compute_relational_diagnostics(
    stored,
    all_eligible_real,
    same_class_real,
    pipeline,
):
    """Measure structural/relational consistency against BOTH all-eligible and same-class references."""
    n = len(stored)
    if n == 0:
        return dict(
            rows=0,
            state_bbox_outside_all_eligible=0,
            state_bbox_outside_all_eligible_pct=0.0,
            state_bbox_outside_same_class=0,
            state_bbox_outside_same_class_pct=0.0,
            unseen_hour_sunrise_sunset=0,
            unseen_hour_sunrise_sunset_pct=0.0,
            unseen_state_timezone=0,
            unseen_state_timezone_pct=0.0,
            unseen_sunrise_civil_twilight=0,
            unseen_sunrise_civil_twilight_pct=0.0,
            numeric_outside_real_minmax_cells=0,
        )

    def _bbox_outside(ref_df):
        supp = ref_df.groupby("State").agg(
            {"Start_Lat": ["min", "max"], "Start_Lng": ["min", "max"]}
        )
        out = 0
        for st, grp in stored.groupby("State"):
            if st not in supp.index:
                out += len(grp)
                continue
            b = supp.loc[st]
            out += int(
                (
                    ~grp.Start_Lat.between(
                        b[("Start_Lat", "min")] - TOLERANCE,
                        b[("Start_Lat", "max")] + TOLERANCE,
                    )
                    | ~grp.Start_Lng.between(
                        b[("Start_Lng", "min")] - TOLERANCE,
                        b[("Start_Lng", "max")] + TOLERANCE,
                    )
                ).sum()
            )
        return out

    bbox_all = _bbox_outside(all_eligible_real)
    bbox_cls = _bbox_outside(same_class_real)

    day_pairs = set(zip(all_eligible_real["Hour"], all_eligible_real["Sunrise_Sunset"]))
    unseen_day = sum((h, s) not in day_pairs for h, s in zip(stored["Hour"], stored["Sunrise_Sunset"]))

    st_tz_pairs = set(zip(all_eligible_real["State"], all_eligible_real["Timezone"]))
    unseen_st_tz = sum((a, b) not in st_tz_pairs for a, b in zip(stored["State"], stored["Timezone"]))

    tw_pairs = set(zip(all_eligible_real["Sunrise_Sunset"], all_eligible_real["Civil_Twilight"]))
    unseen_tw = sum((a, b) not in tw_pairs for a, b in zip(stored["Sunrise_Sunset"], stored["Civil_Twilight"]))

    oob_cells = 0
    for feat in NUMERICAL:
        lo = float(same_class_real[feat].min())
        hi = float(same_class_real[feat].max())
        oob_cells += int(((stored[feat] < lo - TOLERANCE) | (stored[feat] > hi + TOLERANCE)).sum())

    return dict(
        rows=n,
        state_bbox_outside_all_eligible=int(bbox_all),
        state_bbox_outside_all_eligible_pct=round(100.0 * bbox_all / n, 3),
        state_bbox_outside_same_class=int(bbox_cls),
        state_bbox_outside_same_class_pct=round(100.0 * bbox_cls / n, 3),
        unseen_hour_sunrise_sunset=int(unseen_day),
        unseen_hour_sunrise_sunset_pct=round(100.0 * unseen_day / n, 3),
        unseen_state_timezone=int(unseen_st_tz),
        unseen_state_timezone_pct=round(100.0 * unseen_st_tz / n, 3),
        unseen_sunrise_civil_twilight=int(unseen_tw),
        unseen_sunrise_civil_twilight_pct=round(100.0 * unseen_tw / n, 3),
        numeric_outside_real_minmax_cells=int(oob_cells),
    )
