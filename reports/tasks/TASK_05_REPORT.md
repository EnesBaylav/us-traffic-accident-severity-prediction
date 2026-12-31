# TASK-05 — Data Quality Audit

## 1. Executive Summary

{
  "raw_rows": 7728394,
  "exact_groups": 0,
  "exact_excess": 0,
  "duplicate_id_groups": 0,
  "confirmed_repeated_record_groups": 0,
  "strong_candidate_groups": 410466,
  "strong_candidate_rows": 950503,
  "boundary_relaxed_pairs": 0,
  "development_conflict_groups_by_category": [
    {
      "category": "CONFIRMED_NON_TARGET_RECORD_IDENTITY",
      "group_count": 0
    },
    {
      "category": "POTENTIAL_REPEATED_INCIDENT",
      "group_count": 21364
    },
    {
      "category": "DUPLICATE_ID_LABEL_DISAGREEMENT_UNVERIFIED",
      "group_count": 0
    }
  ],
  "hard_invalid_unique_numeric_cells": 3,
  "suspicious_rule_hits": 249,
  "invalid_categorical_cells": 0,
  "invalid_boolean_cells": 0,
  "proposed_unique_excluded_rows": 0
}

## 2. Data Quality Methodology

Full raw population, disk-backed DuckDB cache with 2 GB engine memory limit and two threads. Zero-based parsed CSV data-record position; header excluded; quoted multiline field remains one record. CSV passes this invocation: 0. Checksum status: NOT_RECOMPUTED_CACHE_REUSE. Parsed strings are retained literally for record equality. Audit keys may normalize case/trim only for potential-incident search. The retained database is an audit projection/cache, not a final model dataset.

## 3. Exact Duplicate Analysis

~~~text
 duplicate_groups  rows_in_groups  excess_rows  max_group_size  total_rows  unique_rows  duplicate_percentage  group_rows_percentage                 equality_scope  hash_candidate_rows  equality_verified
                0               0            0               0     7728394      7728394                   0.0                    0.0              ALL_46_RAW_FIELDS                    0               True
                0               0            0               0     7728394      7728394                   0.0                    0.0 ALL_RAW_FIELDS_EXCEPT_SEVERITY                    0               True
~~~

Group members and excess rows are distinct quantities. Candidate hashes only narrow the search; DuckDB compares original columns. Non-target record equality drives label-independent retention. Lowest row index is canonical because verified identical non-target records share the same start time.

## 4. Duplicate ID Analysis

~~~text
 missing_id_count  unique_id_count  duplicate_id_groups  rows_with_duplicate_ids  duplicate_id_excess  duplicate_ids_identical_content  duplicate_ids_differing_content  duplicate_ids_across_sources  duplicate_ids_across_partitions  source_id_excess                                                                      identity_policy
                0          7728394                    0                      0.0                  0.0                                0                                0                             0                                0                 0 ID alone is not verified global incident identity; differing content REVIEW_REQUIRED
~~~

Global ID uniqueness is measured, not assumed. Differing content under one ID remains REVIEW_REQUIRED. No test label decision resolves such collisions.

## 5. Potential Repeated Incidents

~~~text
                           category groups_or_pairs affected_rows                       scope                automatic_exclusion
         CONFIRMED_EXACT_DUPLICATES               0             0         FULL_RAW_POPULATION D001 verified full-record equality
STRONG_REPEATED_INCIDENT_CANDIDATES          410466        950503         FULL_RAW_POPULATION                                 NO
  WEAK_REPEATED_INCIDENT_CANDIDATES               0             0 SPLIT_BOUNDARY_WINDOWS_ONLY                                 NO
                  AMBIGUOUS_MATCHES               0             0 SPLIT_BOUNDARY_WINDOWS_ONLY                                 NO
            RELAXED_FULL_POPULATION    NOT_MEASURED  NOT_MEASURED                NOT_MEASURED                                 NO
~~~

Full strict key scan uses exact parsed time and coordinates plus compatible State/Street. Relaxed matching is limited to both sides of accepted split boundaries within five minutes and 100 m, with spatial cKDTree blocking and Haversine verification. Full-population relaxed coverage is NOT_MEASURED. Individual pair candidates are retained without transitive group union or automatic deletion.

## 6. Conflicting Label Analysis

~~~text
                                  category  group_count  affected_rows                                                                                                                                                                                                                                                                                             severity_combinations                                                                                                          source_distribution                 scope                                  ambiguity_type                      decision
      CONFIRMED_NON_TARGET_RECORD_IDENTITY            0              0                                                                                                                                                                                                                                                                                                                []                                                                                                                           [] TRAIN_VALIDATION_ONLY          Verified raw identity excluding target QUARANTINE_CONFIRMED_CONFLICT
               POTENTIAL_REPEATED_INCIDENT        21364          49808 [{"combination": "2,4", "group_count": 20681}, {"combination": "2,3", "group_count": 550}, {"combination": "1,3", "group_count": 1}, {"combination": "3,4", "group_count": 100}, {"combination": "1,2", "group_count": 24}, {"combination": "1,4", "group_count": 6}, {"combination": "2,3,4", "group_count": 2}] [{"Source": "Source1", "row_count": 49050}, {"Source": "Source2", "row_count": 732}, {"Source": "Source3", "row_count": 26}] TRAIN_VALIDATION_ONLY Similar incidents may be independent or updated               REVIEW_REQUIRED
DUPLICATE_ID_LABEL_DISAGREEMENT_UNVERIFIED            0              0                                                                                                                                                                                                                                                                                    NOT_MEASURED_IF_GROUPS_NONZERO                                                                                              See duplicate_id_review.parquet TRAIN_VALIDATION_ONLY                  ID update/collision unresolved               REVIEW_REQUIRED
~~~

Only TRAIN and VALIDATION are explored for disagreements. Verified non-target record identity conflicts are proposed for quarantine with original labels retained. Similar independent events can have different impact labels. Category counts overlap and must not be summed as a unique conflict-group total.

## 7. Cross-Partition Leakage Risk

~~~text
partition_left partition_right                   category  groups_or_pairs                       scope                identity_status
         TRAIN      VALIDATION     CONFIRMED_EXACT_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
         TRAIN      VALIDATION CONFIRMED_NONTARGET_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
         TRAIN      VALIDATION  STRONG_POTENTIAL_INCIDENT                0         FULL_RAW_POPULATION                 CANDIDATE_ONLY
         TRAIN      VALIDATION RELAXED_BOUNDARY_CANDIDATE                0 SPLIT_BOUNDARY_WINDOWS_ONLY                 CANDIDATE_ONLY
         TRAIN      VALIDATION       UNVERIFIED_SHARED_ID                0         FULL_RAW_POPULATION ID_GLOBAL_IDENTITY_NOT_ASSUMED
         TRAIN            TEST     CONFIRMED_EXACT_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
         TRAIN            TEST CONFIRMED_NONTARGET_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
         TRAIN            TEST  STRONG_POTENTIAL_INCIDENT                0         FULL_RAW_POPULATION                 CANDIDATE_ONLY
         TRAIN            TEST RELAXED_BOUNDARY_CANDIDATE                0 SPLIT_BOUNDARY_WINDOWS_ONLY                 CANDIDATE_ONLY
         TRAIN            TEST       UNVERIFIED_SHARED_ID                0         FULL_RAW_POPULATION ID_GLOBAL_IDENTITY_NOT_ASSUMED
    VALIDATION            TEST     CONFIRMED_EXACT_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
    VALIDATION            TEST CONFIRMED_NONTARGET_RECORD                0         FULL_RAW_POPULATION      CONFIRMED_RECORD_EQUALITY
    VALIDATION            TEST  STRONG_POTENTIAL_INCIDENT                0         FULL_RAW_POPULATION                 CANDIDATE_ONLY
    VALIDATION            TEST RELAXED_BOUNDARY_CANDIDATE                0 SPLIT_BOUNDARY_WINDOWS_ONLY                 CANDIDATE_ONLY
    VALIDATION            TEST       UNVERIFIED_SHARED_ID                0         FULL_RAW_POPULATION ID_GLOBAL_IDENTITY_NOT_ASSUMED
~~~

Future records are never moved into earlier partitions. Common ID alone does not establish verified event identity. Exact equality necessarily includes identical start time; boundary fuzzy candidates remain unresolved audit risks.

## 8. Numerical Validity

~~~text
          feature rule_id                        rule_definition    rule_type                                           measurement_unit                                                                                evidence  affected_count  affected_percentage                 proposed_action               scope applied_or_planned
        Start_Lat    N01A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
        Start_Lat    N01B                      x < -90 OR x > 90 HARD_INVALID                                                    degrees User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
        Start_Lng    N02A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
        Start_Lng    N02B                    x < -180 OR x > 180 HARD_INVALID                                                    degrees User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
   Temperature(F)    N03A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
   Temperature(F)    N03S                    x < -100 OR x > 140   SUSPICIOUS                                                 Fahrenheit       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              22             0.000285                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
    Wind_Chill(F)    N04A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
    Wind_Chill(F)    N04S                    x < -140 OR x > 140   SUSPICIOUS                                                 Fahrenheit       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              15             0.000194                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
      Humidity(%)    N05A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
      Humidity(%)    N05B                       x < 0 OR x > 100 HARD_INVALID                                                    percent User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
     Pressure(in)    N06A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
     Pressure(in)    N06B                                 x <= 0 HARD_INVALID inches; positive atmospheric pressure independent of scale User-specified mathematical/physical validity examples; no train-distribution threshold               3             0.000039 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
     Pressure(in)    N06S                                 x > 35   SUSPICIOUS                                                     inches       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              86             0.001113                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
   Visibility(mi)    N07A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
   Visibility(mi)    N07B                                  x < 0 HARD_INVALID                                                      miles User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
   Visibility(mi)    N07S                                x > 100   SUSPICIOUS                                                      miles       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              15             0.000194                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
  Wind_Speed(mph)    N08A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
  Wind_Speed(mph)    N08B                                  x < 0 HARD_INVALID                                                 miles/hour User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
  Wind_Speed(mph)    N08S                                x > 150   SUSPICIOUS                                                 miles/hour       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              51             0.000660                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
Precipitation(in)    N09A Non-finite or unparsable numeric value HARD_INVALID                                                source unit                                             raw field numeric semantics; TASK-01 schema               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
Precipitation(in)    N09B                                  x < 0 HARD_INVALID                     inches; accumulation period unverified User-specified mathematical/physical validity examples; no train-distribution threshold               0             0.000000 CONVERT_INVALID_CELL_TO_MISSING FULL_RAW_POPULATION            PLANNED
Precipitation(in)    N09S                                 x > 10   SUSPICIOUS                     inches; accumulation period unverified       UNVERIFIED diagnostic operational reference only; no external hard limit asserted              60             0.000776                 REVIEW_REQUIRED FULL_RAW_POPULATION            PLANNED
~~~

Hard rules use user-specified mathematical/physical examples. Operational cutoffs such as temperature >140 F are UNVERIFIED diagnostic references and SUSPICIOUS only. Units and weather accumulation/measurement conventions remain partly inferred. Per-rule hits can overlap; unique invalid cell counts are separately deduplicated. Proposed action is cell-level INVALID_TO_MISSING.

## 9. Categorical and Boolean Validity

~~~text
              feature              rule_id  invalid_count  empty_string_count  whitespace_inconsistent_rows  case_or_trim_variant_groups                                                     unseen_in_train_by_partition                        decision                                                                                                           vocabulary_evidence                                                  unknown_policy                   rare_category_policy
               Source NO_CLOSED_VOCABULARY              0                   0                             0                            0                                                                               []                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
               Street NO_CLOSED_VOCABULARY              0               10869                       1696520                        86972 [{"_partition": "TEST", "n": 401678}, {"_partition": "VALIDATION", "n": 301864}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
                 City NO_CLOSED_VOCABULARY              0                 253                             0                           55    [{"_partition": "TEST", "n": 15601}, {"_partition": "VALIDATION", "n": 8145}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
               County NO_CLOSED_VOCABULARY              0                   0                             0                           24    [{"_partition": "TEST", "n": 14843}, {"_partition": "VALIDATION", "n": 6725}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
                State              C_STATE              0                   0                             0                            0                                                                               []                 REVIEW_REQUIRED Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              Zipcode NO_CLOSED_VOCABULARY              0                1915                             0                            0 [{"_partition": "TEST", "n": 416992}, {"_partition": "VALIDATION", "n": 451397}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              Country            C_COUNTRY              0                   0                             0                            0                                                                               []                 REVIEW_REQUIRED Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
             Timezone           C_TIMEZONE              0                7808                             0                            0                                                                               []                 REVIEW_REQUIRED Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
         Airport_Code NO_CLOSED_VOCABULARY              0               22635                             0                            0       [{"_partition": "TEST", "n": 365}, {"_partition": "VALIDATION", "n": 565}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
       Wind_Direction NO_CLOSED_VOCABULARY              0              175206                             0                            1                                                                               []                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
    Weather_Condition NO_CLOSED_VOCABULARY              0              173459                             0                            0         [{"_partition": "TEST", "n": 86}, {"_partition": "VALIDATION", "n": 48}]                            KEEP Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              Amenity               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
                 Bump               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
             Crossing               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
             Give_Way               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
             Junction               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              No_Exit               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              Railway               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
           Roundabout               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
              Station               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
                 Stop               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
      Traffic_Calming               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
       Traffic_Signal               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
         Turning_Loop               C_BOOL              0                   0                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
       Sunrise_Sunset           C_DAYNIGHT              0               23246                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
       Civil_Twilight           C_DAYNIGHT              0               23246                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
    Nautical_Twilight           C_DAYNIGHT              0               23246                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
Astronomical_Twilight           C_DAYNIGHT              0               23246                             0                            0                                                                               [] CONVERT_INVALID_CELL_TO_MISSING Booleans and day/night explicit contract; state postal code set incl territories; IANA zone names; US dataset country support Unseen training category is not invalid; encoder handling later Rarity alone does not imply invalidity
~~~

Empty strings, whitespace/case variants, closed-vocabulary violations and unseen training categories are distinct. Wind/weather categories are not invalidated due to rarity. Normalization proposals are stored separately and unconfirmed equivalences are not merged.

## 10. Date Consistency

~~~text
          feature           rule_id                                                                                                                                                                                                                   definition  affected_count  affected_percentage                                   decision applied_or_planned               scope
       Start_Time   D_START_MISSING                                        ("Start_Time" IS NULL OR "Start_Time" IN ('','#N/A','#N/A N/A','#NA','-1.#IND','-1.#QNAN','-NaN','-nan','1.#IND','1.#QNAN','<NA>','N/A','NA','NULL','NaN','None','n/a','nan','null'))               0             0.000000  REVIEW_REQUIRED; ineligible for partition            PLANNED FULL_RAW_POPULATION
       Start_Time     D_START_PARSE                 NOT ("Start_Time" IS NULL OR "Start_Time" IN ('','#N/A','#N/A N/A','#NA','-1.#IND','-1.#QNAN','-NaN','-nan','1.#IND','1.#QNAN','<NA>','N/A','NA','NULL','NaN','None','n/a','nan','null')) AND _start IS NULL               0             0.000000  REVIEW_REQUIRED; ineligible for partition            PLANNED FULL_RAW_POPULATION
       Start_Time    D_START_PERIOD                                                                                                                                                                               _start IS NOT NULL AND _partition='UNASSIGNED'               0             0.000000             REVIEW_REQUIRED; outside study            PLANNED FULL_RAW_POPULATION
         End_Time     D_END_MISSING                                            ("End_Time" IS NULL OR "End_Time" IN ('','#N/A','#N/A N/A','#NA','-1.#IND','-1.#QNAN','-NaN','-nan','1.#IND','1.#QNAN','<NA>','N/A','NA','NULL','NaN','None','n/a','nan','null'))               0             0.000000               KEEP; outcome field excluded            PLANNED FULL_RAW_POPULATION
         End_Time       D_END_PARSE                       NOT ("End_Time" IS NULL OR "End_Time" IN ('','#N/A','#N/A N/A','#NA','-1.#IND','-1.#QNAN','-NaN','-nan','1.#IND','1.#QNAN','<NA>','N/A','NA','NULL','NaN','None','n/a','nan','null')) AND _end IS NULL               0             0.000000 REVIEW_REQUIRED; no automatic row deletion            PLANNED FULL_RAW_POPULATION
         End_Time      D_END_BEFORE                                                                                                                                                                                                                _end < _start               0             0.000000 REVIEW_REQUIRED; no automatic row deletion            PLANNED FULL_RAW_POPULATION
Weather_Timestamp   D_WEATHER_PARSE NOT ("Weather_Timestamp" IS NULL OR "Weather_Timestamp" IN ('','#N/A','#N/A N/A','#NA','-1.#IND','-1.#QNAN','-NaN','-nan','1.#IND','1.#QNAN','<NA>','N/A','NA','NULL','NaN','None','n/a','nan','null')) AND _weather IS NULL               0             0.000000            MASK_WEATHER_BY_TIMESTAMP later            PLANNED FULL_RAW_POPULATION
Weather_Timestamp  D_WEATHER_FUTURE                                                                                                                                                                                                            _weather > _start         3787674            49.009846            MASK_WEATHER_BY_TIMESTAMP later            PLANNED FULL_RAW_POPULATION
Weather_Timestamp D_WEATHER_UNKNOWN                                                                                                                                                                                           _weather IS NULL OR _start IS NULL          120228             1.555666            MASK_WEATHER_BY_TIMESTAMP later            PLANNED FULL_RAW_POPULATION
~~~

Recorded timestamp conventions follow TASK-04. Invalid starts prevent partition eligibility. Inconsistent end times are audited without automatic whole-row removal. Future/unknown weather invokes the later nine-feature guard. Physical validity and timestamp masking counts remain separate.

## 11. Zero and Near-Zero Variance

~~~text
              feature feature_type  nonmissing_count  missing_count  unique_nonmissing most_frequent_value  most_frequent_percentage_nonmissing   variance  all_missing  zero_variance  minority_value_proportion  near_zero_variance                               diagnostic_reference                     scope                      decision                                            sample_and_fold_recheck
            Start_Lat    numerical           3328427              0            1089682           37.808498                             0.017125  23.964727        False          False                   0.999829               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
            Start_Lng    numerical           3328427              0            1074137 -122.36685200000001                             0.017336 300.715627        False          False                   0.999827               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
                State  categorical           3328427              0                 49                  CA                            23.172327        NaN        False          False                   0.768277               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
             Timezone  categorical           3324874           3553                  4          US/Eastern                            42.385787        NaN        False          False                   0.576142               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
       Temperature(F)    numerical           3266122          62305                832                68.0                             2.187426 350.884105        False          False                   0.978126               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
        Wind_Chill(F)    numerical           1465046        1863381                974                63.0                             1.813117 564.646511        False          False                   0.981869               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
          Humidity(%)    numerical           3262474          65953                100               100.0                             4.168401 511.296857        False          False                   0.958316               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
         Pressure(in)    numerical           3275059          53368               1015               30.01                             2.123870   0.639729        False          False                   0.978761               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
       Visibility(mi)    numerical           3255990          72437                 82                10.0                            79.192934   8.440037        False          False                   0.208071               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
       Wind_Direction  categorical           3274943          53484                 24                Calm                            11.253845        NaN        False          False                   0.887462               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
      Wind_Speed(mph)    numerical           2878882         449545                155                 4.6                             7.559011  27.638296        False          False                   0.924410               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
    Precipitation(in)    numerical           1310089        2018338                256                 0.0                            81.934586   0.042133        False          False                   0.180654               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
    Weather_Condition  categorical           3255882          72545                125               Clear                            24.839444        NaN        False          False                   0.751606               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
              Amenity      boolean           3328427              0                  2               False                            98.615652   0.013652        False          False                   0.013843               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
                 Bump      boolean           3328427              0                  2               False                            99.966651   0.000333        False          False                   0.000333                True Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW             KEEP_RARE_FEATURE TASK-07 realized training sample; future fold-train quality checks
             Crossing      boolean           3328427              0                  2               False                            86.983942   0.113219        False          False                   0.130161               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
             Give_Way      boolean           3328427              0                  2               False                            99.419425   0.005772        False          False                   0.005806               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
             Junction      boolean           3328427              0                  2               False                            91.623100   0.076752        False          False                   0.083769               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
              No_Exit      boolean           3328427              0                  2               False                            99.742581   0.002568        False          False                   0.002574               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
              Railway      boolean           3328427              0                  2               False                            99.024975   0.009655        False          False                   0.009750               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
           Roundabout      boolean           3328427              0                  2               False                            99.996755   0.000032        False          False                   0.000032                True Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW             KEEP_RARE_FEATURE TASK-07 realized training sample; future fold-train quality checks
              Station      boolean           3328427              0                  2               False                            97.403999   0.025286        False          False                   0.025960               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
                 Stop      boolean           3328427              0                  2               False                            97.157156   0.027620        False          False                   0.028428               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
      Traffic_Calming      boolean           3328427              0                  2               False                            99.912992   0.000869        False          False                   0.000870                True Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW             KEEP_RARE_FEATURE TASK-07 realized training sample; future fold-train quality checks
       Traffic_Signal      boolean           3328427              0                  2               False                            80.104115   0.159374        False          False                   0.198959               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
       Sunrise_Sunset  categorical           3328298            129                  2                 Day                            73.212825        NaN        False          False                   0.267872               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
       Civil_Twilight  categorical           3328298            129                  2                 Day                            78.293260        NaN        False          False                   0.217067               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
    Nautical_Twilight  categorical           3328298            129                  2                 Day                            83.405452        NaN        False          False                   0.165945               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
Astronomical_Twilight  categorical           3328298            129                  2                 Day                            87.230080        NaN        False          False                   0.127699               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW                          KEEP TASK-07 realized training sample; future fold-train quality checks
              Country  categorical           3328427              0                  1                  US                           100.000000        NaN        False           True                   0.000000               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW EXCLUDE_ZERO_VARIANCE_FEATURE TASK-07 realized training sample; future fold-train quality checks
         Turning_Loop      boolean           3328427              0                  1               False                           100.000000   0.000000        False           True                   0.000000               False Minority proportion <=0.1%; no automatic exclusion TRAIN_POPULATION_RAW_VIEW EXCLUDE_ZERO_VARIANCE_FEATURE TASK-07 realized training sample; future fold-train quality checks
~~~

These are raw TRAIN-population statistics. The supplied prior true counts (Turning_Loop 0, Roundabout 249, Bump 3514, Traffic_Calming 7598, No_Exit 19545) describe the full raw dataset, not TRAIN. Minority-value proportion <=0.1% is diagnostic only. Actual 150,000-row training and temporal CV fold-train sets must be rechecked. Country and Turning_Loop remain outside the main feature design.

## 12. Quality Decision Register

~~~text
                                issue_type         rule_id                                                                                                                       affected_features  affected_rows affected_cells                                                                                                                     evidence                          decision                                                                                                                justification                                                                              fit_scope                 applied_or_planned
                     Exact repeated record       D001/D002                                                                                                               all non-target raw fields              0   NOT_MEASURED                                               Verified literal equality; D002 additionally requires nonmissing Source and ID EXCLUDE_CONFIRMED_REPEATED_RECORD                                               Verified literal equality; D002 additionally requires nonmissing Source and ID Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
               Potential repeated incident       P001/P002                                                                                                           time,coordinates,State,Street         950503   NOT_MEASURED                                                                                       Similarity does not establish identity                   REVIEW_REQUIRED                                                                                       Similarity does not establish identity Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
Confirmed development conflicting identity            L001                                                                                                          verified non-target raw fields              0   NOT_MEASURED                                                                             TRAIN/VALIDATION only; labels retained unchanged     QUARANTINE_CONFIRMED_CONFLICT                                                                             TRAIN/VALIDATION only; labels retained unchanged Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Hard invalid numeric cells              N*                                                                                                                    candidate numericals              3              3                                                            Mathematical bounds and non-finiteness; unique cells counted once   CONVERT_INVALID_CELL_TO_MISSING                                                            Mathematical bounds and non-finiteness; unique cells counted once Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                    Future/unknown weather     D_WEATHER_* Temperature(F),Wind_Chill(F),Humidity(%),Pressure(in),Visibility(mi),Wind_Direction,Wind_Speed(mph),Precipitation(in),Weather_Condition        3907902   NOT_MEASURED                                      Task-04 guard; actual masking deferred; overlaps with natural/invalid retained in audit         MASK_WEATHER_BY_TIMESTAMP                                      Task-04 guard; actual masking deferred; overlaps with natural/invalid retained in audit Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Existing constant features            Z001                                                                                                                    Country,Turning_Loop NOT_APPLICABLE   NOT_MEASURED                                                                                            TASK-01 full data and TRAIN audit     EXCLUDE_ZERO_VARIANCE_FEATURE                                                                                            TASK-01 full data and TRAIN audit Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                  Rare road infrastructure            Z002                                                                                                 Roundabout,Bump,Traffic_Calming,No_Exit NOT_APPLICABLE   NOT_MEASURED                                                                 Rarity is diagnostic; realized sample and fold recheck later                 KEEP_RARE_FEATURE                                                                 Rarity is diagnostic; realized sample and fold recheck later Train-only for feature filtering; predefined label-independent applicability elsewhere PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N03S                                                                                                                          Temperature(F)             22             22                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N04S                                                                                                                           Wind_Chill(F)             15             15                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N06S                                                                                                                            Pressure(in)             86             86                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N07S                                                                                                                          Visibility(mi)             15             15                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N08S                                                                                                                         Wind_Speed(mph)             51             51                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
                Suspicious numerical value            N09S                                                                                                                       Precipitation(in)             60             60                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                   REVIEW_REQUIRED                                            UNVERIFIED diagnostic operational reference only; no external hard limit asserted                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
         Category whitespace/case variants C_NORMALIZATION                                                                                                                                  Street   NOT_MEASURED   NOT_MEASURED 86972 case/trim variant groups; 1696520 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                   REVIEW_REQUIRED 86972 case/trim variant groups; 1696520 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
         Category whitespace/case variants C_NORMALIZATION                                                                                                                                    City   NOT_MEASURED   NOT_MEASURED          55 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                   REVIEW_REQUIRED          55 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
         Category whitespace/case variants C_NORMALIZATION                                                                                                                                  County   NOT_MEASURED   NOT_MEASURED          24 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                   REVIEW_REQUIRED          24 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
         Category whitespace/case variants C_NORMALIZATION                                                                                                                          Wind_Direction   NOT_MEASURED   NOT_MEASURED           1 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                   REVIEW_REQUIRED           1 case/trim variant groups; 0 whitespace rows. Combined unique affected rows NOT_MEASURED. No unconfirmed merging.                              Predeclared audit rules; no test target relationship used PROPOSED_NOT_APPLIED_TO_MODEL_DATA
~~~

All model-data actions are proposed. The union of excluded row indices is counted once. Natural missingness has priority, then INVALID_TO_MISSING, TIMESTAMP_MASKED and INJECTED_MISSING. Audit rule overlap may be retained without double-counting missing cells.

## 13. Post-Quality Sampling Feasibility

~~~text
 partition  Severity  original_population  proposed_excluded_rows  eligible_population  exclusion_percentage  planned_sample_size  remaining_class_count  expected_sample_class_count  sampling_feasible                                   status                                                         test_policy
     TRAIN         1              3328427                       0              3328427                   0.0               150000                  14778                   665.990271               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
     TRAIN         2              3328427                       0              3328427                   0.0               150000                2254735                101612.638643               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
     TRAIN         3              3328427                       0              3328427                   0.0               150000                 955131                 43044.251834               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
     TRAIN         4              3328427                       0              3328427                   0.0               150000                 103783                  4677.119252               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
VALIDATION         1              2390882                       0              2390882                   0.0                50000                  14713                   307.689798               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
VALIDATION         2              2390882                       0              2390882                   0.0                50000                2059328                 43066.282652               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
VALIDATION         3              2390882                       0              2390882                   0.0                50000                 266249                  5568.007957               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
VALIDATION         4              2390882                       0              2390882                   0.0                50000                  50592                  1058.019593               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
      TEST         1              2009085                       0              2009085                   0.0                50000                  37875                   942.593270               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
      TEST         2              2009085                       0              2009085                   0.0                50000                1842918                 45864.610009               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
      TEST         3              2009085                       0              2009085                   0.0                50000                  77957                  1940.112041               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
      TEST         4              2009085                       0              2009085                   0.0                50000                  50335                  1252.684680               True PROPOSED_ELIGIBILITY_NOT_CLEANED_DATASET Fixed label-independent exclusions and aggregate class support only
~~~

Before/after eligibility is a proposed-exclusion calculation, not a physically cleaned dataset. Existing cutoffs and 150000/50000/50000 targets remain fixed. Test use is limited to predeclared eligibility rules and aggregate class support.

## 14. Presentation Materials

### Data Quality Overview

7,728,394 real raw records; one checksum-verified CSV ingest. No cleaned modeling dataset has been created.

### Duplicate Records Analysis

0 exact duplicate groups; 0 repeated-ID groups. 410,466 strict similarity groups are review candidates, not confirmed event duplicates. Relaxed full-population matching is NOT_MEASURED.

### Data Validity Issues

3 hard-invalid numeric cells are proposed for INVALID_TO_MISSING. 249 suspicious rule hits remain review-only. Weather availability is assessed separately.

### Zero and Near-Zero Variance

Raw TRAIN constants: Country, Turning_Loop. Rare road features remain eligible pending realized-sample/fold-train checks.

### Data Quality Decisions

Proposed actions are not applied. Similarity and statistical rarity alone do not justify removal. Missing provenance order: natural, invalid, timestamp masked, injected.

### Before vs. After Quality Eligibility

0 unique proposed exclusions. Fixed targets 150,000/50,000/50,000 are feasible: True. This is eligibility accounting, not a physically cleaned dataset.

**How did you identify duplicates?**

Hash candidates were checked against all original field values. Exact record equality, ID collisions and fuzzy incident similarity are separate.

Hash adaylarını bütün özgün alanlarla doğruladık. Tam kayıt eşitliği, ID çakışması ve benzer olay adaylarını ayrı tuttuk.

**How did you validate numerical values?**

We used predeclared mathematical bounds and separated hard-invalid cells from unverified suspicious thresholds.

Önceden belirlenmiş matematiksel sınırları kullandık. Kesin geçersiz hücreleri doğrulanmamış şüpheli eşiklerden ayırdık.

**Why did you not delete all outliers?**

Statistical rarity alone does not establish invalidity. IQR analysis belongs to TASK-06; valid extreme conditions can matter.

İstatistiksel seyreklik tek başına geçersizlik kanıtı değildir. IQR analizi TASK-06 kapsamındadır. Geçerli uç koşullar bilgi taşıyabilir.

**Why did you retain rare features?**

Rarity is diagnostic, not an automatic exclusion rule. We will recheck actual training samples and fold-train support.

Seyreklik tanısal bir bulgudur. Otomatik çıkarma kuralı değildir. Gerçek train örneklemi ve fold-train desteği tekrar denetlenecek.

**How did you prevent repeated incidents from leaking across partitions?**

Verified repeated records use deterministic chronological retention; uncertain matches remain audit risks and are not silently merged.

Doğrulanan tekrar kayıtlarında kronolojik ve deterministik tutma politikası kullandık. Belirsiz eşleşmeleri birleştirmeden risk olarak raporladık.

- ../figures/quality/duplicate_issue_distribution.png
- ../figures/quality/numerical_validity_issues.png
- ../figures/quality/boolean_feature_rarity.png
- ../figures/quality/quality_eligibility_by_partition.png
- ../figures/quality/data_quality_decisions.png

## 15. Computational Resource Usage

~~~json
{
  "resources": {
    "execution_seconds": 165.053,
    "peak_process_ram_bytes": 2308915200,
    "peak_process_ram_mib": 2201.95,
    "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
    "scope": "This Python process, from validator startup through artifact generation"
  },
  "peak_quality_disk_bytes": 4819846123,
  "current_quality_disk_bytes": 1207664471
}
~~~

Successful resumed invocation only. Initial CSV ingestion and failed-invocation RAM/runtime peaks NOT_MEASURED; see run log for chronology. Disk peak is for this invocation including retained cache.

Two SQL reserved-alias errors corrected; completed checksum-verified cache reused with zero extra raw CSV passes. Historical failure retained in quality/resolved_execution_failure.json.

Disk usage includes retained audit cache, manifests and transient spill. No new pass is needed to revise plots.

## 16. Limitations and Risks

- Full relaxed matching NOT_MEASURED; exhaustive strict candidates plus relaxed split-boundary windows
- Record identity differs from verified incident identity; fuzzy matches remain unresolved
- Physical operational thresholds beyond user hard rules are suspicious only
- No cleaned/final dataset, feature fit, sampling, imputation or model training executed

Exact/non-target equality includes all raw columns as defined. Missing spellings and whitespace are not normalized. Fuzzy scope is explicitly limited; zero is never substituted for unmeasured relaxed coverage. Test label disagreements are not explored. The cache and rule/manifest keys are audit-only and must not enter model feature lists.

## 17. Generated Artifacts

- reports/tables/data_quality_summary.csv
- reports/tables/exact_duplicate_summary.csv
- reports/tables/duplicate_id_summary.csv
- reports/tables/repeated_incident_summary.csv
- reports/tables/conflicting_label_summary.csv
- reports/tables/cross_partition_duplicate_summary.csv
- reports/tables/numerical_validity_summary.csv
- reports/tables/categorical_validity_summary.csv
- reports/tables/datetime_validity_summary.csv
- reports/tables/zero_variance_summary.csv
- reports/tables/near_zero_variance_summary.csv
- reports/tables/data_quality_decision_register.csv
- reports/tables/post_quality_sampling_feasibility.csv

- data/interim/quality/confirmed_development_conflict_rows.parquet
- data/interim/quality/confirmed_duplicate_groups.parquet
- data/interim/quality/duplicate_id_review.parquet
- data/interim/quality/invalid_numeric_cells.parquet
- data/interim/quality/potential_repeated_incidents.parquet
- data/interim/quality/proposed_row_exclusions.parquet
- data/interim/quality/relaxed_boundary_candidates.parquet
- data/interim/quality/verified_nontarget_record_groups.parquet

- configs/data_quality_policy.json
- data/interim/quality/quality_rules_v1.json
- data/interim/quality/audit_v1.duckdb
- data/interim/quality/ingest_v1.json
- data/interim/quality/fixture_validation.json
- data/interim/quality/category_normalization_proposals.csv
- reports/tasks/TASK_05_REPORT.md
- reports/tasks/TASK_05_SUMMARY.json
- reports/tasks/TASK_05_TERMINAL.txt
- reports/tasks/TASK_05_RUN.log

## 18. Final Task Status

COMPLETE_WITH_WARNINGS

Passed checks 32; failed checks 0.

~~~text
                                                                                     check status
                                                              Raw checksum matches TASK-01   PASS
                                           Raw row indices unique, dense and deterministic   PASS
                                                                    Exact counts reconcile   PASS
                                                  Real equality used after hash candidates   PASS
                                                                 Exclusion manifest unique   PASS
                                                            Only supported exclusion rules   PASS
                                                 Fuzzy groups never excluded by similarity   PASS
                                                              Eligibility totals reconcile   PASS
                                                                  Accepted dates unchanged   PASS
                                                        Earlier report artifacts preserved   PASS
                                                                   Raw file stat unchanged   PASS
                                    Exact duplicates include target and literal whitespace   PASS
                                            Non-target equality detects conflicting record   PASS
                                                             Raw whitespace not normalized   PASS
                                           Deterministic canonical uses smallest raw index   PASS
                                    Invalid humidity separated from suspicious temperature   PASS
                                              Finite check treats infinity as hard invalid   PASS
                                                        Haversine within diagnostic radius   PASS
                                                             Weather contract BEFORE_START   PASS
                                                                 Weather contract AT_START   PASS
                                                              Weather contract AFTER_START   PASS
                                                                  Weather contract UNKNOWN   PASS
                                                         Exclusion indices union is unique   PASS
Actual SQL fixtures: hash collisions, repeat/conflict eligibility and test-label isolation   PASS
                 SQL fixtures including train-mode aggregation pass after final code edits   PASS
    Actual event timestamps reconcile with chronological assignments; no future rows moved   PASS
                                   TRAIN statistics use exact TRAIN population denominator   PASS
               Only existing constant features excluded; diagnostic rare features retained   PASS
                                                           All 13 requested tables present   PASS
                                                All five PNG figures have 300 DPI metadata   PASS
                   Every Parquet audit manifest contains row-index key, rule ID and reason   PASS
                                 Saved hard-invalid numeric manifest matches summary cells   PASS
~~~
