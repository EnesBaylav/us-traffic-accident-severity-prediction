# TASK-07 — Data Distribution & Outlier Analysis (IQR)

## 1. Executive Summary

COMPLETE_WITH_WARNINGS. 37 checks PASS; 0 FAIL. No rows removed. TRAIN/VALIDATION guarded feature files created, original lock unchanged.

~~~text
          Feature          Q1         Q3       IQR  Lower Fence  Upper Fence  Outliers  Outlier %
        Start_Lat   33.606340  40.326504  6.720164    23.526094    50.406750         0   0.000000
        Start_Lng -117.433694 -80.903568 36.530126  -172.228884   -26.108378         0   0.000000
   Temperature(F)   48.900000  75.000000 26.100000     9.750000   114.150000       454   0.614136
    Wind_Chill(F)   33.000000  70.000000 37.000000   -22.500000   125.500000        48   0.143734
      Humidity(%)   49.000000  85.000000 36.000000    -5.000000   139.000000         0   0.000000
     Pressure(in)   29.770000  30.100000  0.330000    29.275000    30.595000      9008  12.160156
   Visibility(mi)   10.000000  10.000000  0.000000    10.000000    10.000000     15703  21.306070
  Wind_Speed(mph)    4.600000  10.400000  5.800000    -4.100000    19.100000      2089   3.196878
Precipitation(in)    0.000000   0.000000  0.000000     0.000000     0.000000      5686  18.920538
~~~

## 2. Working Dataset Scope

Only WORKING_DATASET_V1 TRAIN 150,000 and VALIDATION 50,000 contents used. Test bytes accessed only for permitted SHA-256 verification. Full raw CSV and full disk DuckDB never opened. No resampling. Approved 29 base features; six cyclical components remain TASK-11. Audit index is a Parquet linkage field, excluded from model feature columns.

## 3. Deterministic Data Preparation

Stateless src/deterministic_preparation.py selects approved fields, recognizes unchanged natural missing tokens while converting numeric float64/nullable Boolean/string types, converts only approved hard-invalid cells and applies the timestamp guard. Numeric parse failures are INVALID_TO_MISSING/PARSING_ERROR, never NATURAL_MISSING. State/timezone vocabulary issues remain REVIEW, without category merging. Target and timestamps/Source are separate metadata; no learned encoding. Separate statistical audit flags may overlap, but missingness causes are exclusive.

## 4. Weather Timestamp Guard

~~~text
 partition   rows  before_start_records  at_start_records  after_start_records  unknown_records  weather_cells  already_missing_weather_cells  natural_missing_weather_cells  invalid_weather_cells  newly_masked_weather_cells  remaining_observed_weather_cells  blocked_records  already_missing_cells_in_blocked_records                                                                                        timestamp_semantics
     TRAIN 150000                 74081               290                73763             1866        1350000                         211520                         211520                      0                      566379                            572101            75629                                    114282 Recorded naive timestamps, pandas format=mixed; no timezone conversion; publication/access time unverified
VALIDATION  50000                 24277               385                24411              927         450000                          12348                          12348                      0                      217679                            219973            25338                                     10363 Recorded naive timestamps, pandas format=mixed; no timezone conversion; publication/access time unverified
~~~

BEFORE_START/AT_START preserve observed cells; AFTER_START/UNKNOWN mask all nine weather fields. Already-missing cells retain their natural/invalid cause. Pandas format=mixed, errors=coerce follows TASK05 recorded timestamp semantics, without timezone conversion. Publication and access times remain unverified. Weather-group and timestamps are audit-only.

## 5. Numerical Data Distribution

~~~text
          feature          scope       unit  total_rows  valid_observations  missing_observations       mean  standard_deviation     minimum   maximum          Q1     median         Q3  skewness    kurtosis  zero_count  zero_percentage_among_observed                                                  moment_definition
        Start_Lat RAW_TRAIN_VIEW    degrees      150000              150000                     0  36.517979            4.897437   24.569963  48.98978   33.606340  35.870861  40.326504  0.025124   -0.553408           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
        Start_Lng RAW_TRAIN_VIEW    degrees      150000              150000                     0 -95.719291           17.359385 -124.497228 -68.04284 -117.433694 -91.024429 -80.903568 -0.384039   -1.407151           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
   Temperature(F) RAW_TRAIN_VIEW Fahrenheit      150000              147222                  2778  61.359924           18.678677  -77.800000 129.20000   49.000000  63.000000  75.200000 -0.462080   -0.044643          36                        0.024453 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
    Wind_Chill(F) RAW_TRAIN_VIEW Fahrenheit      150000               66291                 83709  51.325391           23.746824  -54.100000 115.00000   33.500000  54.000000  70.000000 -0.281306   -0.462488          27                        0.040730 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
      Humidity(%) RAW_TRAIN_VIEW    percent      150000              147056                  2944  65.610550           22.599978    2.000000 100.00000   49.000000  68.000000  85.000000 -0.410617   -0.700707           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
     Pressure(in) RAW_TRAIN_VIEW     inches      150000              147562                  2438  29.774124            0.800991    2.990000  31.15000   29.770000  29.960000  30.100000 -4.930642   36.009645           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
   Visibility(mi) RAW_TRAIN_VIEW      miles      150000              146801                  3199   9.093258            2.883321    0.000000  80.00000   10.000000  10.000000  10.000000  3.136085   67.613261          60                        0.040872 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
  Wind_Speed(mph) RAW_TRAIN_VIEW        mph      150000              129872                 20128   8.205695            5.289186    0.000000 703.10000    4.600000   7.000000  10.400000 18.177828 2294.649999        8917                        6.865991 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
Precipitation(in) RAW_TRAIN_VIEW     inches      150000               59318                 90682   0.016491            0.183770    0.000000  10.00000    0.000000   0.000000   0.000000 48.493024 2598.097605       48458                       81.691898 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
~~~

~~~text
          feature              scope       unit  total_rows  valid_observations  missing_observations       mean  standard_deviation     minimum   maximum          Q1     median         Q3  skewness    kurtosis  zero_count  zero_percentage_among_observed                                                  moment_definition
        Start_Lat GUARDED_TRAIN_VIEW    degrees      150000              150000                     0  36.517979            4.897437   24.569963  48.98978   33.606340  35.870861  40.326504  0.025124   -0.553408           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
        Start_Lng GUARDED_TRAIN_VIEW    degrees      150000              150000                     0 -95.719291           17.359385 -124.497228 -68.04284 -117.433694 -91.024429 -80.903568 -0.384039   -1.407151           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
   Temperature(F) GUARDED_TRAIN_VIEW Fahrenheit      150000               73925                 76075  61.243574           18.712121  -27.400000 129.20000   48.900000  63.000000  75.000000 -0.455568   -0.075275          17                        0.022996 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
    Wind_Chill(F) GUARDED_TRAIN_VIEW Fahrenheit      150000               33395                116605  51.083785           23.747932  -51.300000 115.00000   33.000000  54.000000  70.000000 -0.268111   -0.482333          15                        0.044917 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
      Humidity(%) GUARDED_TRAIN_VIEW    percent      150000               73828                 76172  65.892724           22.723394    2.000000 100.00000   49.000000  68.000000  85.000000 -0.422608   -0.709290           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
     Pressure(in) GUARDED_TRAIN_VIEW     inches      150000               74078                 75922  29.772746            0.805278    2.990000  31.15000   29.770000  29.960000  30.100000 -5.149814   44.079680           0                        0.000000 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
   Visibility(mi) GUARDED_TRAIN_VIEW      miles      150000               73702                 76298   9.067097            2.858763    0.000000  80.00000   10.000000  10.000000  10.000000  2.739792   61.418392          33                        0.044775 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
  Wind_Speed(mph) GUARDED_TRAIN_VIEW        mph      150000               65345                 84655   8.210399            5.634219    0.000000 703.10000    4.600000   7.000000  10.400000 29.308860 3541.001858        4477                        6.851328 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
Precipitation(in) GUARDED_TRAIN_VIEW     inches      150000               30052                119948   0.017896            0.184603    0.000000  10.00000    0.000000   0.000000   0.000000 47.335398 2522.852122       24366                       81.079462 pandas unbiased sample skew and Fisher excess kurtosis; std ddof=1
~~~

RAW numeric observations mean finite parsable values, before physical rules/guard. Guarded results include validity and availability filtering. Missing values are excluded from moments/quantiles. Sample std ddof=1; pandas sample skew and Fisher excess kurtosis. No categorical or Boolean numerical IQR.

## 6. IQR Methodology and Results

Q1 = pandas quantile(.25, interpolation="linear"); Q3 = quantile(.75). IQR = Q3-Q1. Fences = Q1-1.5×IQR and Q3+1.5×IQR. Strict < or > only; equality/missing values are not outliers. All thresholds fit once on GUARDED_TRAIN_VIEW. Validation applies those exact frozen thresholds. Each feature has its own IQR.

~~~text
          feature partition       unit  nonmissing_count  missing_count          Q1     median         Q3       IQR  lower_fence  upper_fence fit_partition           fit_view interpolation  lower_outlier_count  upper_outlier_count  total_outlier_count  outlier_percentage_among_observed  outlier_percentage_among_all_rows  iqr_zero                                                                                         interpretation                                              decision
        Start_Lat     TRAIN    degrees            150000              0   33.606340  35.870861  40.326504  6.720164    23.526094    50.406750         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                           0.000000     False                                     Coordinate distribution tails do not establish physical invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
        Start_Lng     TRAIN    degrees            150000              0 -117.433694 -91.024429 -80.903568 36.530126  -172.228884   -26.108378         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                           0.000000     False                                     Coordinate distribution tails do not establish physical invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
   Temperature(F)     TRAIN Fahrenheit             73925          76075   48.900000  63.000000  75.000000 26.100000     9.750000   114.150000         TRAIN GUARDED_TRAIN_VIEW        linear                  451                    3                  454                           0.614136                           0.302667     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
    Wind_Chill(F)     TRAIN Fahrenheit             33395         116605   33.000000  54.000000  70.000000 37.000000   -22.500000   125.500000         TRAIN GUARDED_TRAIN_VIEW        linear                   48                    0                   48                           0.143734                           0.032000     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
      Humidity(%)     TRAIN    percent             73828          76172   49.000000  68.000000  85.000000 36.000000    -5.000000   139.000000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                           0.000000     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
     Pressure(in)     TRAIN     inches             74078          75922   29.770000  29.960000  30.100000  0.330000    29.275000    30.595000         TRAIN GUARDED_TRAIN_VIEW        linear                 8648                  360                 9008                          12.160156                           6.005333     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
   Visibility(mi)     TRAIN      miles             73702          76298   10.000000  10.000000  10.000000  0.000000    10.000000    10.000000         TRAIN GUARDED_TRAIN_VIEW        linear                15299                  404                15703                          21.306070                          10.468667      True Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
  Wind_Speed(mph)     TRAIN        mph             65345          84655    4.600000   7.000000  10.400000  5.800000    -4.100000    19.100000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                 2089                 2089                           3.196878                           1.392667     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
Precipitation(in)     TRAIN     inches             30052         119948    0.000000   0.000000   0.000000  0.000000     0.000000     0.000000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                 5686                 5686                          18.920538                           3.790667      True Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
~~~

~~~text
          feature  partition       unit  nonmissing_count  missing_count          Q1     median         Q3       IQR  lower_fence  upper_fence fit_partition           fit_view interpolation  lower_outlier_count  upper_outlier_count  total_outlier_count  outlier_percentage_among_observed  outlier_percentage_among_all_rows  iqr_zero                                                                                         interpretation                                              decision
        Start_Lat VALIDATION    degrees             50000              0   33.606340  35.870861  40.326504  6.720164    23.526094    50.406750         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                              0.000     False                                     Coordinate distribution tails do not establish physical invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
        Start_Lng VALIDATION    degrees             50000              0 -117.433694 -91.024429 -80.903568 36.530126  -172.228884   -26.108378         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                              0.000     False                                     Coordinate distribution tails do not establish physical invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
   Temperature(F) VALIDATION Fahrenheit             24537          25463   48.900000  63.000000  75.000000 26.100000     9.750000   114.150000         TRAIN GUARDED_TRAIN_VIEW        linear                  173                    1                  174                           0.709133                              0.348     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
    Wind_Chill(F) VALIDATION Fahrenheit             24382          25618   33.000000  54.000000  70.000000 37.000000   -22.500000   125.500000         TRAIN GUARDED_TRAIN_VIEW        linear                   22                    0                   22                           0.090230                              0.044     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
      Humidity(%) VALIDATION    percent             24494          25506   49.000000  68.000000  85.000000 36.000000    -5.000000   139.000000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                    0                    0                           0.000000                              0.000     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
     Pressure(in) VALIDATION     inches             24615          25385   29.770000  29.960000  30.100000  0.330000    29.275000    30.595000         TRAIN GUARDED_TRAIN_VIEW        linear                 7254                    1                 7255                          29.473898                             14.510     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
   Visibility(mi) VALIDATION      miles             24525          25475   10.000000  10.000000  10.000000  0.000000    10.000000    10.000000         TRAIN GUARDED_TRAIN_VIEW        linear                 4801                   81                 4882                          19.906218                              9.764      True Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
  Wind_Speed(mph) VALIDATION        mph             24447          25553    4.600000   7.000000  10.400000  5.800000    -4.100000    19.100000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                  583                  583                           2.384751                              1.166     False                Statistical tail under fixed training fences; validity and availability remain separate KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
Precipitation(in) VALIDATION     inches             23993          26007    0.000000   0.000000   0.000000  0.000000     0.000000     0.000000         TRAIN GUARDED_TRAIN_VIEW        linear                    0                 1671                 1671                           6.964531                              3.342      True Zero IQR: every observed value different from central value can be flagged; not evidence of invalidity KEEP_STATISTICAL_OUTLIERS; NO_CLIPPING_OR_ROW_REMOVAL
~~~

~~~text
 partition  total_statistical_outlier_cells  unique_rows_with_outliers  rows_with_multiple_outlier_cells  removed_outlier_rows
     TRAIN                            32988                      25497                              6507                     0
VALIDATION                            14587                      11212                              2744                     0
~~~

## 7. Zero-IQR and Zero-Inflated Features

~~~text
          feature              scope  observed_count  zero_count  zero_percentage_among_observed  dominant_value  dominant_value_count  dominant_value_percentage  classical_iqr  classical_outlier_count            conditional_scope  conditional_observed_count  conditional_Q1  conditional_median  conditional_Q3  conditional_IQR  conditional_lower_fence  conditional_upper_fence  conditional_outlier_count                                                                                            decision
Precipitation(in) GUARDED_TRAIN_VIEW           30052       24366                       81.079462             0.0                 24366                  81.079462            0.0                     5686  POSITIVE_PRECIPITATION_ONLY                        5686            0.01                0.03            0.09             0.08                    -0.11                     0.21                        485 Separate TRAIN diagnostic only; never replaces classical IQR or applies new invalidity/removal rule
   Visibility(mi) GUARDED_TRAIN_VIEW           73702          33                        0.044775            10.0                 57999                  78.693930            0.0                    15703 NON_DOMINANT_VISIBILITY_ONLY                       15703            3.00                5.00            8.00             5.00                    -4.50                    15.50                        240 Separate TRAIN diagnostic only; never replaces classical IQR or applies new invalidity/removal rule
~~~

Conditional positive precipitation/non-dominant visibility diagnostics are TRAIN-only and never replace classical IQR. When Q1=Q3, all observed deviations from that center can be flagged. Zero precipitation is not missing precipitation. Visibility values different from its dominant value are not automatically errors.

## 8. Outlier Retention Justification

~~~text
 partition                        category  count                                                                                                                           action
     TRAIN                    HARD_INVALID      0                                                                                                          CONVERT_CELL_TO_MISSING
     TRAIN                      SUSPICIOUS      1                                                                    KEEP_IF_AVAILABLE; otherwise timestamp-mask, not invalidation
     TRAIN SUSPICIOUS_OBSERVED_AFTER_GUARD      1                                                                                                                             KEEP
     TRAIN  SUSPICIOUS_MASKED_BY_TIMESTAMP      0                                                                                                        MASK_BY_AVAILABILITY_ONLY
     TRAIN             STATISTICAL_OUTLIER  32988                                                                                                                             KEEP
     TRAIN       UNIQUE_ROWS_WITH_OUTLIERS  25497                                                                                                                        KEEP_ROWS
     TRAIN     ROWS_WITH_MULTIPLE_OUTLIERS   6507                                                                                                                  COUNT_ROWS_ONCE
     TRAIN                 NATURAL_MISSING 211695                                                                                                           PRESERVE_NATURAL_CAUSE
     TRAIN                TIMESTAMP_MASKED 566379                                                                                                MASK_BEFORE_LEARNED_PREPROCESSING
     TRAIN            OUTLIER_ROWS_REMOVED      0                                                                                                                       NO_REMOVAL
     TRAIN                   VALID_EXTREME  32987 KEEP; operational candidate definition: passes declared hard bounds, not suspicious, statistical tail; not proof of authenticity
VALIDATION                    HARD_INVALID      0                                                                                                          CONVERT_CELL_TO_MISSING
VALIDATION                      SUSPICIOUS      0                                                                    KEEP_IF_AVAILABLE; otherwise timestamp-mask, not invalidation
VALIDATION SUSPICIOUS_OBSERVED_AFTER_GUARD      0                                                                                                                             KEEP
VALIDATION  SUSPICIOUS_MASKED_BY_TIMESTAMP      0                                                                                                        MASK_BY_AVAILABILITY_ONLY
VALIDATION             STATISTICAL_OUTLIER  14587                                                                                                                             KEEP
VALIDATION       UNIQUE_ROWS_WITH_OUTLIERS  11212                                                                                                                        KEEP_ROWS
VALIDATION     ROWS_WITH_MULTIPLE_OUTLIERS   2744                                                                                                                  COUNT_ROWS_ONCE
VALIDATION                 NATURAL_MISSING  12918                                                                                                           PRESERVE_NATURAL_CAUSE
VALIDATION                TIMESTAMP_MASKED 217679                                                                                                MASK_BEFORE_LEARNED_PREPROCESSING
VALIDATION            OUTLIER_ROWS_REMOVED      0                                                                                                                       NO_REMOVAL
VALIDATION                   VALID_EXTREME  14587 KEEP; operational candidate definition: passes declared hard bounds, not suspicious, statistical tail; not proof of authenticity
~~~

**Why did you not delete the outliers?**

English: IQR flags distribution tails, not measurement errors. We converted only predeclared hard-invalid cells to missing, applied the weather availability guard, and retained statistical outliers. Zero-inflated precipitation and concentrated visibility can have IQR zero, so automatic deletion would remove many plausible conditions. Coordinate tails can represent valid geography. Robust scaling can be evaluated later using training data only.

Türkçe: IQR, ölçüm hatasını değil dağılımın uçlarını işaretler. Yalnızca önceden belirlenmiş kesin geçersiz hücreleri eksik değere dönüştürdük ve hava verisine zaman erişilebilirliği kuralını uyguladık. İstatistiksel aykırıları koruduk. Yağışın sıfırda, görüş mesafesinin baskın değerde yoğunlaşması IQR değerini sıfıra indirebilir; otomatik silme gerçek koşulları kaybettirebilir. Koordinat uçları geçerli coğrafi bölgeleri gösterebilir. RobustScaler daha sonra yalnızca eğitim verisinde öğrenilerek değerlendirilebilir.


Wind audit:

~~~text
 raw_row_index partition         feature rule_id   category original_value                                                                                    reason  guarded_value_observed final_missing_cause
       2638812     TRAIN Wind_Speed(mph)    N08S SUSPICIOUS          703.1 TASK05 unverified diagnostic reference; retain unless timestamp guard blocks availability                    True            OBSERVED
~~~

If suspicious wind is masked, the reason is unavailable timing, not a new physical-invalidity decision. VALID_EXTREME is an operational candidate flag: passes declared hard bounds, not suspicious, statistically extreme; authenticity is not verified.

## 9. Missingness After Quality Preparation

~~~text
 partition                 stage   rows  features  missing_cells  total_cells  missing_percentage engineered_35_missingness
     TRAIN        RAW_29_NATURAL 150000        29         211695      4350000            4.866552                   PENDING
     TRAIN        AFTER_VALIDITY 150000        29         211695      4350000            4.866552                   PENDING
     TRAIN AFTER_TIMESTAMP_GUARD 150000        29         778074      4350000           17.886759                   PENDING
VALIDATION        RAW_29_NATURAL  50000        29          12918      1450000            0.890897                   PENDING
VALIDATION        AFTER_VALIDITY  50000        29          12918      1450000            0.890897                   PENDING
VALIDATION AFTER_TIMESTAMP_GUARD  50000        29         230597      1450000           15.903241                   PENDING
~~~

Exclusive causes: NATURAL_MISSING → INVALID_TO_MISSING → TIMESTAMP_MASKED. No injection. Count unique row/feature keys once. A guarded rate above 5% is guarded-input missingness, not automatic evidence that a natural/systematic injection academic condition is met. 35 engineered feature missingness remains PENDING.

## 10. Presentation Materials

~~~text
          Feature          Q1         Q3       IQR  Lower Fence  Upper Fence  Outliers  Outlier %
        Start_Lat   33.606340  40.326504  6.720164    23.526094    50.406750         0   0.000000
        Start_Lng -117.433694 -80.903568 36.530126  -172.228884   -26.108378         0   0.000000
   Temperature(F)   48.900000  75.000000 26.100000     9.750000   114.150000       454   0.614136
    Wind_Chill(F)   33.000000  70.000000 37.000000   -22.500000   125.500000        48   0.143734
      Humidity(%)   49.000000  85.000000 36.000000    -5.000000   139.000000         0   0.000000
     Pressure(in)   29.770000  30.100000  0.330000    29.275000    30.595000      9008  12.160156
   Visibility(mi)   10.000000  10.000000  0.000000    10.000000    10.000000     15703  21.306070
  Wind_Speed(mph)    4.600000  10.400000  5.800000    -4.100000    19.100000      2089   3.196878
Precipitation(in)    0.000000   0.000000  0.000000     0.000000     0.000000      5686  18.920538
~~~

**Why did you not delete the outliers?**

English: IQR flags distribution tails, not measurement errors. We converted only predeclared hard-invalid cells to missing, applied the weather availability guard, and retained statistical outliers. Zero-inflated precipitation and concentrated visibility can have IQR zero, so automatic deletion would remove many plausible conditions. Coordinate tails can represent valid geography. Robust scaling can be evaluated later using training data only.

Türkçe: IQR, ölçüm hatasını değil dağılımın uçlarını işaretler. Yalnızca önceden belirlenmiş kesin geçersiz hücreleri eksik değere dönüştürdük ve hava verisine zaman erişilebilirliği kuralını uyguladık. İstatistiksel aykırıları koruduk. Yağışın sıfırda, görüş mesafesinin baskın değerde yoğunlaşması IQR değerini sıfıra indirebilir; otomatik silme gerçek koşulları kaybettirebilir. Koordinat uçları geçerli coğrafi bölgeleri gösterebilir. RobustScaler daha sonra yalnızca eğitim verisinde öğrenilerek değerlendirilebilir.


- reports/figures/outliers/numerical_feature_distribution_grid.png
- reports/figures/outliers/numerical_feature_boxplot_grid.png
- reports/figures/outliers/guarded_feature_boxplot_grid.png
- reports/figures/outliers/feature_wise_iqr_outlier_percentages.png
- reports/figures/outliers/zero_inflated_feature_distributions.png
- reports/figures/outliers/weather_availability_by_development_partition.png
- reports/figures/outliers/missingness_before_after_timestamp_guard.png

Figures are scoped English 300 DPI PNG. Full-range boxplots retain fliers; displayed histogram bins do not remove source observations.

## 11. Validation Results

~~~text
                                                                                 check status
           WORKING_DATASET_V1 remains LOCKED; existing TASK06 checksum verifier passes   PASS
Actual IQR, strict boundary equality, zero-IQR, timestamp and provenance fixtures pass   PASS
                                              TRAIN row count and membership preserved   PASS
                                 TRAIN approved 29 features only, audit index separate   PASS
                                    TRAIN target labels unchanged in separate metadata   PASS
                                              TRAIN original working frame not mutated   PASS
                           TRAIN missing causes exclusively reconcile to missing cells   PASS
                                TRAIN natural missing cells retain original provenance   PASS
                                           TRAIN no future or unknown weather survives   PASS
                                 TRAIN weather cells reconcile without double counting   PASS
                                         VALIDATION row count and membership preserved   PASS
                            VALIDATION approved 29 features only, audit index separate   PASS
                               VALIDATION target labels unchanged in separate metadata   PASS
                                         VALIDATION original working frame not mutated   PASS
                      VALIDATION missing causes exclusively reconcile to missing cells   PASS
                           VALIDATION natural missing cells retain original provenance   PASS
                                      VALIDATION no future or unknown weather survives   PASS
                            VALIDATION weather cells reconcile without double counting   PASS
         Prepared numeric invalid conversions match zero selected TASK06 invalid cells   PASS
           Test content reader explicitly denied; only TRAIN/VALIDATION content loaded   PASS
                        Validation uses identical frozen TRAIN fences and never refits   PASS
                  All thresholds fitted only on guarded TRAIN; nine numerical features   PASS
                                                   TRAIN IQR cell/row counts reconcile   PASS
                                     TRAIN missing cells never flagged as IQR outliers   PASS
                                              VALIDATION IQR cell/row counts reconcile   PASS
                                VALIDATION missing cells never flagged as IQR outliers   PASS
                                 Every zero-IQR feature explicitly identified and kept   PASS
                 Provenance manifest has one exclusive cause per partition/row/feature   PASS
                            Total provenance entries equal total guarded missing cells   PASS
                 All prepared Parquet files round-trip successfully without lost cells   PASS
                                 All saved checksums match prepared artifact manifests   PASS
                                         TRAIN original sealed Parquet bytes unchanged   PASS
                                    VALIDATION original sealed Parquet bytes unchanged   PASS
                                          TEST original sealed Parquet bytes unchanged   PASS
                             SAMPLING_MANIFEST original sealed Parquet bytes unchanged   PASS
                          Earlier task artifacts and existing policy configs preserved   PASS
                      All nine requested summary tables and seven scoped figures exist   PASS
~~~

Deterministic fixture outputs: data/interim/prepared/fixture_results.json. Fixtures are not synthetic model-training data. Original sealed file checksums remain unchanged.

## 12. Computational Resource Usage

~~~json
{
  "execution_seconds": 48.947,
  "peak_process_ram_bytes": 1229594624,
  "peak_process_ram_mib": 1172.63,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
~~~

Measurements cover the current analysis process through artifact generation, not child verification/test process peaks. Full-source passes: 0. Original test is not loaded into a dataframe.

## 13. Limitations and Risks

- Recorded weather timestamp is not a verified publication/access time.
- IQR flags statistical rarity, not physical invalidity; zero-IQR fences can flag many valid values.
- No full-population or test analysis; fences describe TRAIN only.
- 29-feature guarded missingness does not establish academic natural/injection compliance; engineered 35-feature view PENDING.
- Prepared development features are not imputed or encoded/scaled; temporal features and model fitting remain future tasks.

Prepared file checksums and schemas: configs/guarded_dataset_manifest.json. Frozen threshold policy: configs/outlier_policy.json. Detailed provenance and quality/IQR flags: data/interim/prepared/. No test prepared file is created.

## 14. Final Task Status

COMPLETE_WITH_WARNINGS

37 PASS, 0 FAIL. No clipping, winsorization, row exclusion, target modification, artificial missingness, imputation, scaling, learned encoding, synthetic generation or model training. TASK08 not started.
