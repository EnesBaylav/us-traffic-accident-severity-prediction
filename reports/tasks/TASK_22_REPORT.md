# TASK-22 — Error Analysis, Temporal Distribution Shift & Failure Investigation

**Status:** `COMPLETE_WITH_WARNINGS — READY_FOR_TASK23`  
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)  
**Scope:** Strictly post-evaluation, read-only descriptive error analysis of the 10 locked TASK-21 candidates on 50,000 TEST records (2022-01-01 to 2023-03-31). **No new inference, no model training, no preprocessing fit, and no TEST-based tuning were performed.**

---

## 1. Error Taxonomy & Misclassification Structure

- **Traffic-Impact Semantics:** `Severity` denotes traffic-flow impact (1 = lowest traffic impact, 4 = highest traffic impact), NOT medical injury or fatality severity.
- **Most Frequent Confusions:** Primary LightGBM top-3: 2->3:11125, 2->4:3203, 1->2:850
- **Severity 1 Failure Patterns (support = 944):** Primary LGBM/TabNet/Perc collapse 83-90% of Sev1 (n=944) into Sev2; recall <0.01 (REF_P17_01=0.0127)
- **Severity 4 Failure Patterns (support = 1,222):** Primary LGBM recalls 28.2% (344/1222, FP=3303, F1=0.1413); main miss is 4->2 (48%) and 4->3 (23%)
- **Ordinal Label Distance (`|pred - true|`):** LGBM d=0:65.2%, d=1:27.0%, d=2:7.8%, d=3:0.0% *(Auxiliary traffic-impact ordinal diagnostic only; does not imply equal physical intervals or operational cost.)*

See [error_analysis_summary.csv](../tables/error_analysis_summary.csv), [error_confusion_pairs.csv](../tables/error_confusion_pairs.csv), and [error_ordinal_distance.csv](../tables/error_ordinal_distance.csv).

---

## 2. Temporal Distribution Shift & Monthly Performance

- **TRAIN -> TEST Label Shift:** TVD=0.2537 (JSD_base2=0.3050); Sev2 67.8%->91.7%, Sev3 28.7%->4.0%, Sev1 0.42%->1.89%
- **Monthly Macro F1 Trajectory (2022-01 to 2023-03):** Primary LGBM fixed-4-class 0.233-0.301; present-class 0.235-0.507; 2023 absent classes={'2023-01': [1, 3], '2023-02': [1, 3], '2023-03': [1, 3]}
- **Absent Classes in 2023:** Fixed-4-class Macro F1 and present-class-only Macro F1 are reported separately in [temporal_monthly_performance.csv](../tables/temporal_monthly_performance.csv); absent-class recall/F1 are explicitly marked `NOT_ESTIMABLE`, and small-support subgroups (`n<100` -> `LOW_SUPPORT`, class `<20` -> `LOW_CLASS_SUPPORT`) are flagged rather than dropped.

---

## 3. Source-Related & Geographic/Contextual Diagnostics

- **Source Shift (Diagnostic Metadata Only, Never a Predictor):** TRAIN={'Source1': 27.4633, 'Source2': 70.9247, 'Source3': 1.612} -> TEST={'Source1': 88.122, 'Source2': 11.058, 'Source3': 0.82}
  - Source-stratified class distributions and error rates are documented in [source_error_analysis.csv](../tables/source_error_analysis.csv). Because feed labeling provenance is not independently audited, label-policy change or concept drift is NOT claimed as proven cause.
- **Geographic Findings:** Top-support states: CA(n=11288,err=15.0%), FL(n=7080,err=34.4%), VA(n=2767,err=61.4%) (error rates != road safety risk) *(State error rates reflect dataset/model error concentrations, NOT road-safety or crash risk.)*
- **Contextual Subgroups:** Hour-of-day, Weekday/Weekend, Month, Sunrise/Sunset, Traffic_Signal, Crossing, and Junction breakdowns are saved in [contextual_error_analysis.csv](../tables/contextual_error_analysis.csv).

---

## 4. Weather Missingness, Availability & No-Weather Paired Comparison

- **Weather Missingness & Availability:** Primary LGBM by availability: AFTER_START:err=38.6%, AT_START:err=27.7%, BEFORE_START:err=31.0%, UNKNOWN:err=40.1%; natural vs timestamp-masked kept separate
- **Paired Descriptive No-Weather Comparison:** No-Weather LGBM (0.2732) vs Real B0 LGBM (0.2691): delta=+0.0040 (both_ok=32620, now_only=2089, w_only=3138)
  - Natural missingness and timestamp-masked missingness (`AFTER_START` / `UNKNOWN`) are kept strictly separate in [missingness_error_analysis.csv](../tables/missingness_error_analysis.csv). Performance differences between Weather and No-Weather LightGBM are descriptive observations and NOT causal proof of weather harm.

---

## 5. Covariate Shift Diagnostics (Observed Views, TRAIN-Anchored)

- **Largest Observed Covariate Shifts (TRAIN -> TEST):** Pressure(in)(KS=0.299), Wind_Chill(F)(KS=0.183); Weather_Condition(TVD=0.476), Wind_Direction(TVD=0.337)
- Numerical shifts (KS, Wasserstein, TRAIN-std normalized Wasserstein) and categorical shifts (TVD, JSD, unseen categories) are computed on observed values (after timestamp guard for weather) in [covariate_shift_summary.csv](../tables/covariate_shift_summary.csv), including class-conditional Severity 1 and Severity 4 views.

---

## 6. Confidence, Calibration Diagnostics & Ranking Degradation

- **High-Confidence Errors (`max_prob >= 0.80`):** max_prob>=0.80 error rate: Primary LGBM=0.109755, Primary TabNet=0.160925 (uncalibrated)
- **Reliability & ECE:** Computed on fixed bins `[0.25, 0.40, 0.60, 0.80, 0.90, 1.00]` as uncalibrated diagnostics only ([confidence_error_analysis.csv](../tables/confidence_error_analysis.csv)). Perceptron raw decision-score margins are analyzed separately and never conflated with probabilities.
- **Severity 1 Ranking Degradation (VALIDATION -> TEST):** Sev1 ROC-AUC VAL->TEST: LGBM 0.708->0.433, TabNet 0.769->0.495 (see [minority_score_distribution_summary.csv](../tables/minority_score_distribution_summary.csv)).

---

## 7. Three-Model Agreement & Representative Error Case Studies

- **Primary Three-Model Agreement (n=50,000):** All-3-correct = `13,627` (`27.25%`); Exactly-2-correct = `17,309`; Exactly-1-correct = `9,902`; All-3-incorrect = `9,162` (`18.32%`). See [model_agreement_summary.csv](../tables/model_agreement_summary.csv).
- **Representative Error Cases:** `90` deterministic (`seed=42`) anonymized cases (without IDs, street addresses, or exact coordinates; preserving observed vs imputed distinction) are recorded in [representative_error_cases.csv](../tables/representative_error_cases.csv).

---

## 8. Scientific Conclusions (Epistemic Separation)

- **OBSERVED:** Sharp TRAIN->TEST label/Source shift, Sev1 ranking collapse (AUC <0.50), strong Sev3/4 ranking in LGBM, No-Weather parity
- **PLAUSIBLE_EXPLANATION:** Source feed mix shift (Source1/Source2/Source3) and non-stationary traffic-impact reporting across 2016-2023
- **NOT_ESTABLISHED:** Causal root cause of Sev1 shift unproven; weather timestamp publication latency unverified; uncalibrated scores

---

## 9. Business Implications & Deployment Readiness

- **Target Scope:** Retrospective estimation of traffic-flow impact (`Severity` 1–4) for already-occurred incidents. Suitable only for **traffic management research, incident prioritization research, retrospective transportation analytics, and decision-support feasibility studies**.
- **Deployment Readiness:** **NOT_READY_FOR_OPERATIONAL_DEPLOYMENT** due to low Macro F1 (`0.2688` primary LightGBM, `0.2789` secondary LightGBM ROS), severe minority recall failure (`<0.02` on Severity 1), uncalibrated probabilities, weather-timestamp availability ambiguity, and strong temporal/source shift. Must NOT be framed as accident occurrence, medical injury/mortality, or autonomous emergency dispatch prediction.

---

## 10. TASK-21 Reporting Errata (Read-Only Verified; Prior Reports Unmodified)

1. **Real-Only LightGBM Leader:** `REF_L18_10_NO_WEATHER` is also a real-only candidate and achieved TEST Macro F1 `0.273161`, exceeding 35-feature `REF_L18_01_REAL_B0` (`0.269112`) by `+0.004049` (block-bootstrap 95% CI straddles zero).
2. **Severity 1 Recall `<0.01` Statement:** Not true for all 10 registered candidates — `REF_P17_01_REAL_B0` achieved Severity 1 recall `12 / 944 = 0.012712` (`>0.01`), whereas all other 9 candidates had Severity 1 recall `<0.01`.
3. **Severity 4 F1 Leader:** Across all 10 registered candidates, `SEC_DEV_L18_08_ROS` leads Severity 4 F1 at `0.144504`; among the 3 primary CV-selected candidates, `PRIM_LGBM_I20-L02_LGBM_ROS_W025` leads at `0.141302`.
4. **Dummy Macro Trapezoidal PR-AUC = `0.625`:** Verified via deterministic unit fixture (`fixture_6_dummy_constant_score_pr_erratum`). For constant scores, `sklearn.metrics.precision_recall_curve` yields endpoints `(recall=0, precision=1)` and `(recall=1, precision=prevalence)`, whose linear trapezoid area is `(1 + prevalence) / 2` per class and `(1 + 0.25) / 2 = 0.625` macro-averaged — a geometric endpoint artifact, NOT ranking skill (whereas macro Average Precision = `0.2500`).
5. **TASK-21 Execution Time:** `47.25s` is the measured wall time of the successful TASK-21 run; cumulative time across earlier aborted technical-fix invocations was not logged and is therefore `NOT_MEASURED`.
6. **Single Frozen Evaluation Protocol:** Checksums in `configs/final_test_evaluation_manifest.json` confirm zero modifications to `configs/final_test_candidate_registry.json`, locked models, or frozen pipelines across the pre-scoring technical loader fixes (`Transform` TEST helper and `TabNetClassifier` `classes_` load handling). Because two earlier invocations aborted before label reading, the workflow is accurately described as a **single frozen evaluation protocol** rather than claiming only one physical process launch.
