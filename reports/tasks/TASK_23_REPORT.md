# TASK-23 — Feature Importance, SHAP & TabNet Attention Mask Analysis

**Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK24`  
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)  
**Evaluation Source:** Existing guarded VALIDATION (`n=50,000` pool; uniform `n=10,000` for grouped permutation, uniform `n=512` + minority diagnostic subsets for TreeSHAP, uniform `n=1,000` & minority `n=1,000` for TabNet attention masks). **ZERO new TEST inference, ZERO model training, ZERO preprocessing fit, and ZERO feature removal.**

---

## 1. Frozen Feature Lineage & Model Scope

- **9 Analyzed Frozen Models:** 3 primary CV-selected (`PRIM_PERC`, `PRIM_LGBM`, `PRIM_TABN`), 3 real-only references (`REF_P17_01`, `REF_L18_01`, `REF_T19_01`), and 3 secondary diagnostic references (`SEC_DEV_L18_08_ROS`, `SEC_DEV_T19_04_SMOTENC`, `REF_L18_10_NO_WEATHER`). Dummy is excluded from model-specific importance.
- **Exact Frozen Lineage:** 182 encoded sparse columns map deterministically to 35 original features (`29 base + 6 cyclical`) and 32 semantic groups (`Hour`, `DayOfWeek`, `Month` merged); `C0_NO_WEATHER` maps 81 encoded columns to 26 original / 23 semantic groups.

---

## 2. Native Feature Importance (Perceptron, LightGBM & TabNet)

- **Perceptron OvR Coefficients:** State(2.972), Weather_Condition(2.692), Wind_Direction(0.822). *(Note: summing `|coef|` across OHE blocks is affected by category cardinality; linear coefficients are not probabilities or causal effects.)*
- **LightGBM Native Gain & Split:**
  - Top Gain: Start_Lng(16.4%), Start_Lat(15.2%), State(13.4%) (Geo total=46.4%) (Geography total gain share = `46.45%`).
  - Top Split: Start_Lat(14.4%), Start_Lng(14.2%), Hour(10.2%).
  - Gain and split share distinct semantics and suffer from high-cardinality and correlated-feature biases.
- **TabNet Global Importance & 3-Step Sparsemax Masks:**
  - Top Global: Month(0.169), Start_Lat(0.145), Timezone(0.113).
  - Sparsity by Step (Primary TabNet, Uniform `n=1,000`): S0:91.7%(2.9 active), S1:92.5%(2.6 active), S2:89.5%(3.7 active).
  - Most Selected Features by Step: S0:[State(0.172), No_Exit(0.125)]; S1:[Month_Sin(0.347), Junction(0.287)]; S2:[Start_Lat(0.392), Timezone(0.303)].
  - Sparsemax masks zero out ~85–95% of features per step, selecting only a few features per incident; masks are non-negative attention weights, NOT signed or causal contributions.

---

## 3. Common Grouped Permutation Importance (VALIDATION n=10,000, 3 Shared Repeats)

- **Top Features by Model:** LGBM:Start_Lng(0.044), Start_Lat(0.041), State(0.027); TabNet:Timezone(0.009), State(0.008), Start_Lat(0.007); Perc:Start_Lng(0.024), State(0.020), Start_Lat(0.014)
- **Bundle Diagnostics (Separate from Single-Feature Ranks):**
  - Geography Bundle (`Start_Lat`, `Start_Lng`, `State`, `Timezone`): LGBM=+0.0610, TabNet=+0.0276, Perc=+0.0280
  - Weather Bundle (9 weather features): LGBM=+0.0027, TabNet=-0.0049, Perc=+0.0093
- Negative Macro F1 drops are preserved without zero-clipping. Permutation breaks feature correlations and cannot establish causality.

---

## 4. Native LightGBM TreeSHAP Analysis (VALIDATION Uniform n=512)

- **Analyzed Models:** PRIM_LGBM_I20-L02_LGBM_ROS_W025, REF_L18_01_REAL_B0 (native LightGBM TreeSHAP)
- **Additivity Verification:** PASS (max_dev PRIM=2.04e-14, REF=3.20e-14) (exact raw-margin additivity `base_value + sum(SHAP) ≈ raw_score`, NOT probabilities).
- **Signed-First Grouping:** Encoded OHE contributions are summed *signed* per record & class before taking `mean(|.|)`, preventing cancellation across classes or inflation across OHE blocks.
- **Top Class-Specific Features:** Sev1:['Month', 'Start_Lat'], Sev4:['State', 'Hour'] (raw margin units, signed-first grouped)

---

## 5. Cross-Model Comparison & Minority-Class Diagnostics

- **Top-10 Overlap:** LGBM_Gain vs TabNet_Global=5/10; Perm_LGBM vs Perm_TabNet=6/10
- **Rank Agreement (Spearman rho):** Spearman rho: LGBM_Gain vs TabNet_Global=0.267693, LGBM_Gain vs Perm_LGBM=0.256805, Perm_LGBM vs Perm_TabNet=0.578499
- **Mandatory Comparison Visual:** [06_gbdt_feature_importance_vs_tabnet_masking.png](../figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png)
- **Minority-Class Explanation Profiles (VALIDATION Only):** VALIDATION TreeSHAP & TabNet masks show geography/roadway dominance in both TP and FN; descriptive only, not causal proof of TEST failure *(Descriptive profiles on VALIDATION; not direct explanations of TEST errors and not causal proof of minority failure.)*

---

## 6. Scientific Interpretation

1. **Most important features:** Geographic coordinates/state (`Start_Lat`, `Start_Lng`, `State`), road infrastructure (`Traffic_Signal`, `Crossing`, `Junction`), and temporal/weather context dominate across LightGBM gain, TreeSHAP, and permutation importance, while TabNet relies on a sparse subset concentrated in a few features per step.
2. **Geographic reliance & TASK-22 drift link:** High geographic importance co-occurs with TASK-22's strong state-level error variation and Source mix shift (`Source1` 27.5% -> 88.1%), which is an observational link — NOT proof that models directly memorized data feeds.
3. **Weather importance:** Permuting the entire 9-feature Weather bundle produces a modest Macro F1 drop compared to Geography, consistent with TASK-21/22's observation that `No-Weather LightGBM` (`0.2732`) matches or edges `Real B0 LightGBM` (`0.2691`) under heavy timestamp masking.
4. **Native vs. Permutation vs. Causality:** Native tree gain, linear coefficients, TabNet sparsemax masks, TreeSHAP raw margins, and Macro F1 permutation drops measure fundamentally different mathematical quantities; none imply causal accident mechanics.

---

## 7. TASK-22 Reporting Errata (Read-Only Verified; TASK-22 Unmodified)

1. **TASK-22 Peak RAM (`0.0 MiB` -> `NOT_MEASURED`):** Read-only audit of `reports/tasks/TASK_22_SUMMARY.json` and `src/22_error_analysis.py` confirms that `Peak RAM: 0.0 MiB` resulted from a dictionary key mismatch (`peak_rss_mib` vs `ResourceMonitor`'s actual key `peak_process_ram_mib`). Therefore TASK-22 Peak RAM is `NOT_MEASURED` (valid OS peak RAM is properly recorded in TASK-23).
2. **TASK-22 Table Count Reconciliation:** `configs/error_analysis_manifest.json` lists `14` tables (`14` CSV tables matching Section 16's 14 required table filenames). Note that any separate reference to 15 tables in prose is reconciled against the manifest's exact `14` locked CSV tables.
3. **TASK-22 Runtime Distinction:** `15.25s` is the measured wall time of the final successful TASK-22 run; cumulative execution time across both TASK-22 runs (initial run `16.09s` + polished re-run `15.25s`) is distinct from single-run wall time.
