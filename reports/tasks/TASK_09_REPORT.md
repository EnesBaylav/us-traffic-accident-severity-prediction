# TASK-09 — Controlled Missingness Injection & Reconstruction Benchmark Preparation

## 1. Executive Summary

COMPLETE_WITH_WARNINGS. 43 critical checks PASS, 0 FAIL. Experiment artifacts READY_FOR_TASK10; TASK10 itself not executed. Original guarded/locked inputs remain unchanged.

~~~text
        experiment_id  train_rows  features  eligible_weather_cells  injected_cells  natural_missing_cells  invalid_to_missing_cells  timestamp_masked_cells  total_train_missing_cells  guarded_plus_injected_percentage  injected_fraction_of_eligible_pool  synthetic_records  imputation_executed  random_seed
INJ-A0-WORKING29-MCAR      150000        29                  424324          124546                 211695                         0                  566379                     902620                         20.749885                            0.293516                  0                False           42
~~~

## 2. Dataset Scope and Integrity

Only original guarded TRAIN, TRAIN metadata projections, existing TRAIN provenance/flags and existing incident group key intersections were read. VALIDATION/TEST features/metadata contents, raw partitions, full raw CSV and disk audit DuckDB were not opened. TRAIN/source audit checksums were freshly verified. VALIDATION/TEST stored hashes were reused and file stats checked unchanged; no fresh hash/content scan is claimed. No source dataset was overwritten.

## 3. Academic Missingness Denominator

~~~text
                             scope   rows  features  denominator_cells  target_percentage  existing_natural_cells  injected_cells_counted  benchmark_cells_counted  timestamp_cells_counted  natural_plus_injected_cells  natural_plus_injected_percentage  additional_cells_needed                                                       status
WORKING_DATASET_29_PRE_ENGINEERING 250000        29            7250000                  5                  237954                  124546                        0                        0                       362500                          5.000000                        0                               PASS_SCOPED_29_PRE_ENGINEERING
       PLANNED_35_CONDITIONAL_ONLY 250000        35            8750000                  5                  237954                  124546                        0                        0                       362500                          4.142857                    75000 CONDITIONAL_SHORTFALL; ACTUAL_ENGINEERED_MISSINGNESS_PENDING
~~~

Only INJ-A0-WORKING29-MCAR contributes to academic injection accounting. Timestamp masks, invalid conversions and R1/R2/R3 masks are excluded. 35-feature arithmetic assumes six complete derived features and is conditional, not a verified interpretation of the final academic rubric. Actual engineered view remains PENDING.

## 4. Injection Methodology

Eligibility: observed guarded TRAIN values, valid under predeclared hard bounds, BEFORE_START/AT_START weather, no suspicious/review flags, no imputed/synthetic source. All 703.1 mph suspicious wind truth is excluded. Latitude/longitude, State, Booleans, daylight and non-weather fields are not masked. Deterministic ascending raw_row_index and seven-feature list order, row-major pool; NumPy PCG64(42).choice without replacement, exact global n=124546. This is MCAR-style over eligible cells only, not proof of natural MCAR. No per-feature quota or seed search.

{
  "python": "3.11.0",
  "numpy": "2.3.3",
  "pandas": "2.3.3",
  "duckdb": "1.4.3"
}

## 5. Realized Injection Results

~~~text
        experiment_id           feature  eligible_cells  injected_cells  masking_percentage_among_eligible  original_observed_cells  remaining_observed_cells  global_sampling_fraction                                                                selection
INJ-A0-WORKING29-MCAR    Temperature(F)           73925           21737                          29.404126                    73925                     52188                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR     Wind_Chill(F)           33395            9668                          28.950442                    33395                     23727                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR       Humidity(%)           73828           21536                          29.170504                    73828                     52292                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR      Pressure(in)           74078           21841                          29.483787                    74078                     52237                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR    Visibility(mi)           73702           21707                          29.452389                    73702                     51995                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR   Wind_Speed(mph)           65344           19170                          29.337047                    65345                     46175                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
INJ-A0-WORKING29-MCAR Precipitation(in)           30052            8887                          29.572075                    30052                     21165                  0.293516 Uniform WOR across all eligible row-feature pairs; no per-feature quotas
~~~

Missingness rises only in the separate academic TRAIN file; no row membership changes. Global sampling consumes approximately 29.352% of eligible observed weather numerical cells. Baseline and advanced imputation remain unexecuted.

## 6. Missingness Provenance

~~~text
        experiment_id              cause  before_cells  after_cells
INJ-A0-WORKING29-MCAR    NATURAL_MISSING        211695       211695
INJ-A0-WORKING29-MCAR INVALID_TO_MISSING             0            0
INJ-A0-WORKING29-MCAR   TIMESTAMP_MASKED        566379       566379
INJ-A0-WORKING29-MCAR   INJECTED_MISSING             0       124546
INJ-A0-WORKING29-MCAR      TOTAL_MISSING        778074       902620
~~~

Exclusive causes preserve NATURAL_MISSING → INVALID_TO_MISSING → TIMESTAMP_MASKED → INJECTED_MISSING. New mask keys cannot overlap existing missing cells. Prepared data files have 29 features plus raw_row_index linkage, not a learned model feature. Original labels stay in immutable TRAIN metadata and are not exposed to sampling.

## 7. Reconstruction Internal Split

~~~text
      role   rows  fraction      min_Start_Time      max_Start_Time  boundary_timestamp                         timestamp_tie_policy  strict_candidate_cross_partition_groups                  relaxed_risk
       FIT 120000       0.8 2016-02-09T08:06:39 2019-09-20T09:09:00 2019-09-20T09:09:13 All boundary timestamp rows go to evaluation                                        0 NOT_MEASURED; no new matching
EVALUATION  30000       0.2 2019-09-20T09:09:13 2020-04-30T23:35:07 2019-09-20T09:09:13 All boundary timestamp rows go to evaluation                                        0 NOT_MEASURED; no new matching
~~~

Chronological order is Start_Time then raw_row_index. Boundary timestamp ties all enter evaluation; approximate 80/20 sizes are retained rather than splitting ties. Fit inputs reuse original guarded TRAIN through membership keys; no redundant full fit copy. Existing group evidence:

~~~json
{
  "existing_strict_candidate_manifest": "data/interim/quality/potential_repeated_incidents.parquet",
  "manifest_sha256": "97b349ddc7629e2d9aaea3f76d2cdf695220c258cad3bde94b0ac2c741f0af0b",
  "selected_train_candidate_members": 2272,
  "touched_groups": 2218,
  "cross_internal_partition_strict_candidate_groups": 0,
  "full_relaxed_internal_boundary_matching": "NOT_MEASURED; existing TASK05 relaxed windows cover global split boundaries only",
  "interpretation": "Potential incident similarity is not confirmed identity; no exclusion, relocation or new fuzzy matching performed"
}
~~~

These groups are potential similarity, not confirmed identity. No new fuzzy matching, no record relocation or automatic removal.

## 8. MCAR-style Benchmark

~~~text
    record_type experiment_id           feature  eligible_cells  injected_cells  realized_masking_percentage  remaining_eligible_cells  remaining_observed_cells  original_observed_cells                     denominator latitude_band  mean_sampling_weight
FEATURE_SUPPORT  R1_MCAR_CELL    Temperature(F)           14752            1475                     9.998644                   13277.0                   13277.0                  14752.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL     Wind_Chill(F)           14614            1461                     9.997263                   13153.0                   13153.0                  14614.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL       Humidity(%)           14724            1472                     9.997283                   13252.0                   13252.0                  14724.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL      Pressure(in)           14792            1479                     9.998648                   13313.0                   13313.0                  14792.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL    Visibility(mi)           14731            1473                     9.999321                   13258.0                   13258.0                  14731.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL   Wind_Speed(mph)           14652            1465                     9.998635                   13187.0                   13187.0                  14652.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT  R1_MCAR_CELL Precipitation(in)           14176            1417                     9.995767                   12759.0                   12759.0                  14176.0 Eligible observed feature cells           NaN                   NaN
~~~

Each feature masks floor(eligible observed cells /10) with independent deterministic SeedSequence([42,1,feature ordinal]) streams. Denominator is each feature’s eligible evaluation cells, not all records or the academic denominator. Missingness is applied independently to original guarded evaluation.

## 9. MAR-style Benchmark

~~~text
    record_type experiment_id           feature  eligible_cells  injected_cells  realized_masking_percentage  remaining_eligible_cells  remaining_observed_cells  original_observed_cells                     denominator latitude_band  mean_sampling_weight
FEATURE_SUPPORT   R2_MAR_CELL    Temperature(F)           14752            1475                     9.998644                   13277.0                   13277.0                  14752.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL     Wind_Chill(F)           14614            1461                     9.997263                   13153.0                   13153.0                  14614.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL       Humidity(%)           14724            1472                     9.997283                   13252.0                   13252.0                  14724.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL      Pressure(in)           14792            1479                     9.998648                   13313.0                   13313.0                  14792.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL    Visibility(mi)           14731            1473                     9.999321                   13258.0                   13258.0                  14731.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL   Wind_Speed(mph)           14652            1465                     9.998635                   13187.0                   13187.0                  14652.0 Eligible observed feature cells           NaN                   NaN
FEATURE_SUPPORT   R2_MAR_CELL Precipitation(in)           14176            1417                     9.995767                   12759.0                   12759.0                  14176.0 Eligible observed feature cells           NaN                   NaN
~~~

Weight formula: w(latitude)=1+4*clip((latitude-20)/30,0,1); initial p=w/sum(w), weighted sampling without replacement. Clip is only a weight transformation; latitude observations are unchanged. Exact final inclusion probabilities are not equated with normalized initial weights. SeedSequence([42,2,feature ordinal]). Only permitted observed Start_Lat determines weights; no weather magnitude, target, Source or timestamp. Same per-feature budgets as R1. Realized fixed latitude bands:

~~~text
  record_type experiment_id           feature  eligible_cells  injected_cells  realized_masking_percentage  remaining_eligible_cells  remaining_observed_cells  original_observed_cells                                                                     denominator latitude_band  mean_sampling_weight
LATITUDE_BAND   R2_MAR_CELL    Temperature(F)            1123              78                     6.945681                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094606
LATITUDE_BAND   R2_MAR_CELL    Temperature(F)            5222             458                     8.770586                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.778639
LATITUDE_BAND   R2_MAR_CELL    Temperature(F)            4584             442                     9.642234                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.343120
LATITUDE_BAND   R2_MAR_CELL    Temperature(F)            3095             375                    12.116317                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.944325
LATITUDE_BAND   R2_MAR_CELL    Temperature(F)             728             122                    16.758242                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.469862
LATITUDE_BAND   R2_MAR_CELL     Wind_Chill(F)            1122              73                     6.506239                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094573
LATITUDE_BAND   R2_MAR_CELL     Wind_Chill(F)            5188             448                     8.635312                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.778580
LATITUDE_BAND   R2_MAR_CELL     Wind_Chill(F)            4514             447                     9.902525                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.340574
LATITUDE_BAND   R2_MAR_CELL     Wind_Chill(F)            3079             382                    12.406626                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.945039
LATITUDE_BAND   R2_MAR_CELL     Wind_Chill(F)             711             111                    15.611814                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.472543
LATITUDE_BAND   R2_MAR_CELL       Humidity(%)            1121              63                     5.619982                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094892
LATITUDE_BAND   R2_MAR_CELL       Humidity(%)            5207             447                     8.584598                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.778547
LATITUDE_BAND   R2_MAR_CELL       Humidity(%)            4581             478                    10.434403                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.343023
LATITUDE_BAND   R2_MAR_CELL       Humidity(%)            3091             380                    12.293756                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.943869
LATITUDE_BAND   R2_MAR_CELL       Humidity(%)             724             104                    14.364641                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.469300
LATITUDE_BAND   R2_MAR_CELL      Pressure(in)            1124              80                     7.117438                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094647
LATITUDE_BAND   R2_MAR_CELL      Pressure(in)            5243             460                     8.773603                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.779088
LATITUDE_BAND   R2_MAR_CELL      Pressure(in)            4601             475                    10.323843                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.343445
LATITUDE_BAND   R2_MAR_CELL      Pressure(in)            3095             386                    12.471729                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.944047
LATITUDE_BAND   R2_MAR_CELL      Pressure(in)             729              78                    10.699588                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.469794
LATITUDE_BAND   R2_MAR_CELL    Visibility(mi)            1124              78                     6.939502                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094647
LATITUDE_BAND   R2_MAR_CELL    Visibility(mi)            5253             448                     8.528460                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.779194
LATITUDE_BAND   R2_MAR_CELL    Visibility(mi)            4534             487                    10.741067                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.340777
LATITUDE_BAND   R2_MAR_CELL    Visibility(mi)            3090             364                    11.779935                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.944078
LATITUDE_BAND   R2_MAR_CELL    Visibility(mi)             730              96                    13.150685                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.469608
LATITUDE_BAND   R2_MAR_CELL   Wind_Speed(mph)            1123              64                     5.699020                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.094613
LATITUDE_BAND   R2_MAR_CELL   Wind_Speed(mph)            5213             464                     8.900825                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.779087
LATITUDE_BAND   R2_MAR_CELL   Wind_Speed(mph)            4521             449                     9.931431                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.340865
LATITUDE_BAND   R2_MAR_CELL   Wind_Speed(mph)            3082             392                    12.719014                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.944919
LATITUDE_BAND   R2_MAR_CELL   Wind_Speed(mph)             713              96                    13.464236                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.472276
LATITUDE_BAND   R2_MAR_CELL Precipitation(in)            1114              72                     6.463196                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget      [-90,30]              2.093852
LATITUDE_BAND   R2_MAR_CELL Precipitation(in)            4974             443                     8.906313                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (30,35]              2.777116
LATITUDE_BAND   R2_MAR_CELL Precipitation(in)            4275             448                    10.479532                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (35,40]              3.335517
LATITUDE_BAND   R2_MAR_CELL Precipitation(in)            3083             371                    12.033733                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (40,45]              3.944553
LATITUDE_BAND   R2_MAR_CELL Precipitation(in)             730              83                    11.369863                       NaN                       NaN                      NaN Eligible feature cells within fixed latitude band; counts sum to feature budget       (45,90]              4.469608
~~~

## 10. Weather Block Benchmark

~~~text
    record_type    experiment_id           feature  eligible_cells  injected_cells  realized_masking_percentage  remaining_eligible_cells  remaining_observed_cells  original_observed_cells                            denominator latitude_band  mean_sampling_weight
FEATURE_SUPPORT R3_WEATHER_BLOCK    Temperature(F)           13899            1389                     9.993525                   12510.0                   13363.0                  14752.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK     Wind_Chill(F)           13899            1389                     9.993525                   12510.0                   13225.0                  14614.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK       Humidity(%)           13899            1389                     9.993525                   12510.0                   13335.0                  14724.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK      Pressure(in)           13899            1389                     9.993525                   12510.0                   13403.0                  14792.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK    Visibility(mi)           13899            1389                     9.993525                   12510.0                   13342.0                  14731.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK    Wind_Direction           13899            1389                     9.993525                   12510.0                   13263.0                  14652.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK   Wind_Speed(mph)           13899            1389                     9.993525                   12510.0                   13263.0                  14652.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK Precipitation(in)           13899            1389                     9.993525                   12510.0                   12787.0                  14176.0 Complete nine-weather eligible records           NaN                   NaN
FEATURE_SUPPORT R3_WEATHER_BLOCK Weather_Condition           13899            1389                     9.993525                   12510.0                   13345.0                  14734.0 Complete nine-weather eligible records           NaN                   NaN
~~~

~~~text
   experiment_id  evaluation_rows  masked_rows  masked_cells eligible_complete_weather_rows    block_row_rate  sparse_support_warning  independent_from_academic  independent_not_cumulative  performance
R3_WEATHER_BLOCK            30000         1389         12501                          13899 9.993524714008203                   False                       True                        True NOT_MEASURED
~~~

Complete-weather eligibility requires nine observed valid non-suspicious, availability-allowed values. SeedSequence([42,3]) masks floor(n_complete/10) rows, all nine weather fields including Wind_Direction and Weather_Condition. No unavailable/future measurements enlarge support. This simulation cannot demonstrate accuracy for actual unknown timestamp-masked weather.

## 11. Truth Isolation and Leakage Prevention

Academic and each reconstruction scenario have separate masks, truth and masked features. Scenarios never accumulate. Truth values are lossless repr(float64) or exact category strings with declared data_type; this serialization is not learned encoding. Fit input registries contain no truth, target, Source, timestamp, availability or provenance predictors. The original guarded TRAIN also contains held-out evaluation truth; TASK10 must use ReconstructionInputReader.fit_features(), which joins only fit memberships before returning features, and evaluation_features(scenario_id), which reads only the already-masked scenario. Never fit on the full original source file. The returned frames expose exactly 29 feature columns with raw_row_index as an index, not a predictor. src/imputation_experiment_io.py denies unregistered fit/transform paths. Its truth loader requires a future PREDICTIONS_LOCKED receipt with a prediction checksum and experiment-manifest checksum before reading truth. Truth registration must match the exact experiment, and fixed long-form prediction keys must match its registered mask; academic truth cannot be substituted for a benchmark scenario. No production prediction receipts were created now. PREPARATION writes/verifies truth integrity; future evaluators access it only after fixed predictions. This is workflow isolation rather than filesystem/OS security. TASK10 must use these registered readers. B0/A1 share all memberships/masks and categorical handling; No-Weather control and suspicious-wind/zero-IQR validity planning remain unchanged.

## 12. Presentation Materials

Four English 300 DPI PNG figures show realized counts and masks, not imputation performance. Five bilingual oral-defense answers in TASK_09_PRESENTATION_NOTES.md.

- reports/figures/injection/natural_vs_injected_missingness.png
- reports/figures/injection/feature_level_injection_distribution.png
- reports/figures/injection/before_after_academic_injection.png
- reports/figures/injection/mcar_mar_block_missingness_patterns.png

## 13. Validation Results

~~~text
                                                                                           check status
                           WORKING_DATASET_V1 remains LOCKED and guarded source manifest matches   PASS
                                         TRAIN source and audit checksums match guarded manifest   PASS
   Eligibility, mask uniqueness, provenance, timestamp ties, blocks and truth-gate fixtures pass   PASS
                                   TRAIN has 150000 unique rows and exactly 29 approved features   PASS
                                     Original natural/invalid/timestamp counts match prior tasks   PASS
                             Eligible numerical weather pool exactly 424324 observed valid cells   PASS
                    703.1 mph suspicious wind and all flagged cells excluded from eligible truth   PASS
                                                       Academic masks deterministic with seed 42   PASS
                   Exactly 124546 unique academic mask keys, only seven allowed weather features   PASS
                Academic observed/eligible values and original rows preserved; truth round-trips   PASS
                                         All academic missingness causes exclusive and reconcile   PASS
                                    Natural/invalid/timestamp missingness untouched by injection   PASS
                                   Academic feature masking counts sum to global injection count   PASS
                   Working 29-feature natural+injected missingness exactly 362500 / 7250000 = 5%   PASS
                                   Internal fit/evaluation disjoint and complete TRAIN partition   PASS
                                 Internal chronology strict and identical timestamps never split   PASS
                                        R1 and R2 preserve exactly identical per-feature budgets   PASS
                                                       R1 deterministic per-feature seed streams   PASS
                                              R2 deterministic weighted per-feature seed streams   PASS
                                                 R3 deterministic complete-weather row selection   PASS
                             R3 selected rows complete, eligible and nine cells per selected row   PASS
                            R1_MCAR_CELL eligible original truth and only selected cells changed   PASS
                                    R1_MCAR_CELL no academic or other scenario masks accumulated   PASS
                             R2_MAR_CELL eligible original truth and only selected cells changed   PASS
                                     R2_MAR_CELL no academic or other scenario masks accumulated   PASS
                        R3_WEATHER_BLOCK eligible original truth and only selected cells changed   PASS
                                R3_WEATHER_BLOCK no academic or other scenario masks accumulated   PASS
                                      Every R1/R2 feature has floor(10% of eligible cells) masks   PASS
                                          R3 evaluation rows have all nine weather fields masked   PASS
                                            R1_MCAR_CELL truth denied to fit/transform whitelist   PASS
                               R1_MCAR_CELL evaluator truth denied before predictions are locked   PASS
                                             R2_MAR_CELL truth denied to fit/transform whitelist   PASS
                                R2_MAR_CELL evaluator truth denied before predictions are locked   PASS
                                        R3_WEATHER_BLOCK truth denied to fit/transform whitelist   PASS
                           R3_WEATHER_BLOCK evaluator truth denied before predictions are locked   PASS
                                             Academic truth excluded from feature input registry   PASS
                               All exported Parquet checksums verified after lossless round-trip   PASS
Original TRAIN metadata and features unchanged: labels stay linked by immutable source row index   PASS
                       VALIDATION/TEST and all source file stats unchanged without content opens   PASS
                                                      Prior task artifacts and configs preserved   PASS
                                                   Seven requested tables and four figures exist   PASS
            Membership-aware fit reader exposes no original evaluation truth or metadata columns   PASS
                        Membership-aware evaluation reader exposes masked scenario features only   PASS
~~~

Small deterministic fixtures are not synthetic training data. Checks cover eligibility, original observed-cell preservation, count/provenance reconciliation, chronology/ties, independent masks and truth-reader denial.

## 14. Resource Usage

~~~json
{
  "execution_seconds": 15.833,
  "peak_process_ram_bytes": 1030217728,
  "peak_process_ram_mib": 982.49,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
~~~

Current preparation-process measurements, through artifact generation; child fixture process peaks not included. No imputer fitting or model benchmark. No full raw-data passes.

Separate post-execution IO verification (if applicable):

{
  "seconds": 0.736,
  "source": "TRAIN prepared and existing memberships/masked views only; no reselection or data changes",
  "checks": [
    {
      "check": "Membership-aware fit reader exposes no original evaluation truth or metadata columns",
      "status": "PASS"
    },
    {
      "check": "Membership-aware evaluation reader exposes masked scenario features only",
      "status": "PASS"
    }
  ]
}

## 15. Limitations and Risks

- 29-feature compliance is scoped; 35-feature actual missingness remains PENDING, conditional additional shortfall 75000.
- MCAR/MAR experiments concern eligible observed measurements, not verified natural missingness mechanisms.
- R3 is a simulation on eligible observed complete weather rows; it cannot establish accuracy for genuinely unobserved future/unknown weather.
- Strict candidate group intersection checked; full relaxed risk at internal boundary NOT_MEASURED.
- Truth isolation uses registered IO and receipt gates; filesystem permissions are not a separate user-security boundary.
- No reconstruction performance, imputer fit/transform runtime or model performance measured.

All experiment schemas/checksums/roles: configs/injection_experiment_manifest.json and configs/reconstruction_benchmark_manifest.json. Stored scenario metadata repeats frozen RNG/weight definitions for reproducibility.

## 16. Final Task Status

COMPLETE_WITH_WARNINGS

43 PASS, 0 FAIL; ready_for_task10=True only after checks passed. Imputation/model training NOT EXECUTED. TASK10 not started.
