# TASK-15 — Synthetic Data Fidelity & Structural Analysis

## 1. Executive Summary

TASK-15 sentetik veri sadakat (fidelity) ve yapısal tutarlılık analizi tamamlandı (**COMPLETE_WITH_WARNINGS — READY_FOR_TASK16**). Eşit augmentation bütçelerine sahip **SYN-SMOTENC-V1** ve **SYN-CTGAN-V1-SAMPLING-EXTENSION** yöntemleri, aynı ortak eligible gerçek TRAIN referansı (703.1 mph şüpheli gözlem hariç) üzerinden 9 sayısal, 8 nominal, 12 Boolean ve 3 ayrık zaman özniteliğinde sınıf-koşullu (Severity 1 ve 4) olarak karşılaştırıldı.

Full-TRAIN eşit ağırlıklı sınıf-makro (class-macro) özeti: **SMOTENC** vs **CTGAN Extended** — Macro KS: `0.0289` vs `0.5142`; Macro Norm. Wasserstein: `0.0414` vs `0.2598`; Macro Cat. TVD: `0.0421` vs `0.1005`; Mean `|ΔCorr|`: `0.0268` vs `0.0931`. Hiçbir yeni sentetik kayıt üretilmemiş, generator/classifier eğitilmemiş ve VALIDATION/TEST/truth erişilmemiştir.

## 2. Reference Dataset Design & Scope Verification

| scope | target_class | common_eligible_real_rows | ctgan_fit_reference_rows | smotenc_synthetic_rows | ctgan_extended_synthetic_rows | imputed_weather_cells_in_real_ref_pct | real_weather_provenance | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 631 | 631 | 2524 | 2524 | 66.63 | REAL_IMPUTED_NOT_ALL_OBSERVED | False |
| FULL_TRAIN | 4 | 4616 | 4616 | 9232 | 9232 | 71.67 | REAL_IMPUTED_NOT_ALL_OBSERVED | False |
| FOLD_1 | 1 | 25 | 25 | 100 | 100 | 74.86 | REAL_IMPUTED_NOT_ALL_OBSERVED | True |
| FOLD_1 | 4 | 2030 | 2030 | 4060 | 4060 | 73.36 | REAL_IMPUTED_NOT_ALL_OBSERVED | False |
| FOLD_2 | 1 | 30 | 30 | 120 | 120 | 74.29 | REAL_IMPUTED_NOT_ALL_OBSERVED | True |
| FOLD_2 | 4 | 2843 | 2843 | 5686 | 5686 | 73.63 | REAL_IMPUTED_NOT_ALL_OBSERVED | False |
| FOLD_3 | 1 | 32 | 32 | 128 | 128 | 73.66 | REAL_IMPUTED_NOT_ALL_OBSERVED | True |
| FOLD_3 | 4 | 3794 | 3794 | 7588 | 7588 | 72.54 | REAL_IMPUTED_NOT_ALL_OBSERVED | False |

Birincil referans her scope için `P0_PRIMARY_B0` pipeline'ından elde edilen original-unit, completed mixed-type eligible real TRAIN verisidir (`raw_row_index=2638812` hariç, gerçek TRAIN değiştirilmeden). Referans içindeki imputed hava değerleri gerçek meteorolojik gözlem olarak sunulmaz. Ek olarak CTGAN'ın 30.000 satırlık kendi fit membership'i ikincil tanısal referans olarak ölçülmüş; dört sınıflı tüm TRAIN dağılımı minority-only sentetik veriyle doğrudan fidelity skoruna sokulmamıştır.

## 3. Comparative Fidelity Summary (Class-Macro Primary & Record-Weighted Secondary)

| scope | summary_level | method | synthetic_rows | macro_ks | macro_norm_wasserstein | macro_cat_tvd | mean_abs_corr_diff | state_bbox_all_pct | daylight_pct | duplicate_pct | hard_invalid_records | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | CLASS_1 | SMOTENC | 2524 | 0.03324 | 0.04761 | 0.0497 | 0.0346 | 23.93 | 0.872 | 0.0792 | 0 | False |
| FULL_TRAIN | CLASS_1 | CTGAN_EXTENDED | 2524 | 0.49784 | 0.33006 | 0.11094 | 0.125 | 95.563 | 11.529 | 0 | 0 | False |
| FULL_TRAIN | CLASS_4 | SMOTENC | 9232 | 0.02462 | 0.03512 | 0.03441 | 0.01902 | 30.513 | 0.477 | 0.0217 | 0 | False |
| FULL_TRAIN | CLASS_4 | CTGAN_EXTENDED | 9232 | 0.53053 | 0.18958 | 0.09003 | 0.06129 | 88.529 | 13.28 | 0 | 0 | False |
| FULL_TRAIN | CLASS_MACRO_PRIMARY | SMOTENC | 11756 | 0.02893 | 0.04136 | 0.04206 | 0.02681 | 27.221 | 0.674 | 0.0505 | 0 | False |
| FULL_TRAIN | RECORD_WEIGHTED_SECONDARY | SMOTENC | 11756 | 0.02647 | 0.0378 | 0.03769 | 0.02237 | 29.1 | 0.562 | 0.034 | 0 | False |
| FULL_TRAIN | CLASS_MACRO_PRIMARY | CTGAN_EXTENDED | 11756 | 0.51419 | 0.25982 | 0.10048 | 0.09315 | 92.046 | 12.404 | 0 | 0 | False |
| FULL_TRAIN | RECORD_WEIGHTED_SECONDARY | CTGAN_EXTENDED | 11756 | 0.52351 | 0.21974 | 0.09452 | 0.07497 | 90.039 | 12.904 | 0 | 0 | False |

Farklı birim ve anlamlara sahip metrikler gerekçesiz tek bir bileşik skorda toplanmamıştır. Pillar bazında öne çıkan yöntemler: Sayısal Sadakat → **SMOTENC**, Kategorik Sadakat → **SMOTENC**, Korelasyon Korunumu → **SMOTENC**, İlişkisel Tutarlılık → **SMOTENC**. **Önemli:** Yüksek istatistiksel fidelity, sınıflandırma faydasının (utility) daha yüksek olacağını garanti etmez; her iki frozen yöntem de TASK-16 utility değerlendirmesi için korunmaktadır.

## 4. Numerical & Categorical Fidelity + Matched-Size Sensitivity

| scope | target_class | method | matched_n | repeat_seed | membership_digest | macro_ks | macro_norm_wasserstein | macro_cat_tvd | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | SMOTENC | 631 | 42 | 9366b19c17cd218c2e2d0841685f0f7c4511f3fd8718700909ff561931c12a72 | 0.034337 | 0.046491 | 0.053883 | False |
| FULL_TRAIN | 1 | SMOTENC | 631 | 43 | cd791021ce18553188a0120efbb4f6a1feb4dba499ae69b1415a4ac543ee1e8a | 0.032752 | 0.05864 | 0.054434 | False |
| FULL_TRAIN | 1 | SMOTENC | 631 | 44 | 50fbe17da5f02d96fbc092345b9543dc279f65172422a8ce362b9edf8231004d | 0.048952 | 0.071806 | 0.055261 | False |
| FULL_TRAIN | 1 | SMOTENC | 631 | 45 | 46769eaaaca0d5adc6d0c5bb8bd5d40228d68a437e8928f25e41904a06d0f4fe | 0.056876 | 0.064449 | 0.056019 | False |
| FULL_TRAIN | 1 | SMOTENC | 631 | 46 | 9c934c973299200ade6d1b30fa13be400e0cf340e5566a793f7dd842a0fba888 | 0.03557 | 0.052326 | 0.049059 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 631 | 42 | 88942b3cb64b395f8bbe61300b6c944bbb0ba2307d60489c25018181c798bfa5 | 0.493925 | 0.340436 | 0.115552 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 631 | 43 | 51ac57e6576805f8aae342ce15b46b1a9640cceb6d4cf8ab68cc3808ebcf4a6b | 0.489171 | 0.327516 | 0.113278 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 631 | 44 | 304f7190932362ffc3c84e990e08a1cb2531a2ae6729fd66391f02c43aa844f9 | 0.502201 | 0.332554 | 0.113002 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 631 | 45 | 1f407ef25736d9d7c7ea22eea581c4a57968a08e623f8a14cb90192b783faa80 | 0.498855 | 0.330739 | 0.1119 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 631 | 46 | c4044b199c54f9e6865f3b4862079eafd8d0dfae76c57522c8716bf60227f277 | 0.488114 | 0.323748 | 0.112933 | False |
| FULL_TRAIN | 4 | SMOTENC | 4616 | 42 | c3acf617a3707e8256cfd40560238b6daabcbb20167c5f8c0f08cc6541693b81 | 0.024721 | 0.032531 | 0.034587 | False |
| FULL_TRAIN | 4 | SMOTENC | 4616 | 43 | dcd57c0a39e4801a6dfd42b8cf6146b3d70c2d40f81257978b966773c313937c | 0.023734 | 0.033614 | 0.034681 | False |
| FULL_TRAIN | 4 | SMOTENC | 4616 | 44 | c677f052f05f3bf202d0456fe182a5e1921f5873acdc4b9c4b87eb68d9e0b586 | 0.025924 | 0.035623 | 0.034747 | False |
| FULL_TRAIN | 4 | SMOTENC | 4616 | 45 | efc45e2759b869d91bd0a8648011c090f03ae0f623cf109ec9657d97e9bc51f6 | 0.027393 | 0.036074 | 0.034756 | False |
| FULL_TRAIN | 4 | SMOTENC | 4616 | 46 | 7991a0cc1a45d9a51032b79d6cc4e43b018210f5944afa98d460d2f25aeaa265 | 0.026646 | 0.042447 | 0.036386 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 4616 | 42 | c69c50186b73694605d84f5bb3bafe5c5273a5bc32517823d8f7f9520e913ee0 | 0.532014 | 0.184552 | 0.090291 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 4616 | 43 | ebef06fa786c23bbb23a470073b4ba26f357ab356fba8573e41663a2424729e8 | 0.529511 | 0.184991 | 0.089933 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 4616 | 44 | a89038d1c6c1f05a421d5efe46bb2e4b2d35343da64655c6af8366710fd40e52 | 0.531557 | 0.187773 | 0.089556 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 4616 | 45 | 52c744ce6a6ceb74ef93fa0f0eb943d3e887052831c09d74a5949e5a3a99d964 | 0.532303 | 0.186854 | 0.08998 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 4616 | 46 | 3b7ecd8ccc9862dbf56c5aba162a4ace8090b405e75a49e1bca8700b76eb4181 | 0.530233 | 0.189394 | 0.089641 | False |

Sayısal metriklerde Normalized Wasserstein yalnızca ortak gerçek referans STD'si ile bölünmüş (`real_std == 0` ise `NOT_ESTIMABLE`, sıfıra dönüştürülmez); KS p-değerleri yalnızca exploratory olarak kaydedilmiştir. Full-TRAIN için 5 deterministik matched-size alt örnekleme tekrarı (`n=631` Sev 1, `n=4616` Sev 4; seed `42..46`) yapılmış; raporlanan mean/std/min/max değerleri bağımsız örneklem güven aralığı (CI) değildir. Fold 1/2/3 Severity 1 gerçek desteği 25/30/32 olduğu için tüm fold Sev 1 sonuçları `LOW_SUPPORT` olarak işaretlenmiştir.

## 5. Correlation Preservation & Nominal Pair Associations

| scope | target_class | method | correlation_type | estimable_common_pairs | total_possible_pairs | mean_abs_corr_diff | median_abs_corr_diff | max_abs_corr_diff | constant_features_real | constant_features_synth | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | SMOTENC | PEARSON | 78 | 210 | 0.0345982 | 0.0263734 | 0.165293 | Bump;Roundabout | Amenity;Bump;Give_Way;No_Exit;Railway;Roundabout;Stop;Traffic_Calming | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | PEARSON | 78 | 210 | 0.124998 | 0.0861646 | 0.618068 | Bump;Roundabout | Roundabout | False |
| FULL_TRAIN | 4 | SMOTENC | PEARSON | 105 | 210 | 0.0190189 | 0.0122381 | 0.233239 | Bump;Roundabout | Bump;Give_Way;No_Exit;Railway;Roundabout;Traffic_Calming | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | PEARSON | 105 | 210 | 0.0612939 | 0.027552 | 0.55196 | Bump;Roundabout | Roundabout | False |

En çok bozulan ilk 10 korelasyon çifti (Full-TRAIN, Pearson) `synthetic_correlation_differences.csv` içinde tam listelenmiştir; sabit sütunların tanımsız korelasyonları `NaN` korunmuş ve ortak estimable çift maskesi kullanılmıştır.

## 6. Relational Consistency, Real Holdout Calibration & CTGAN Recovery Fidelity

| rows | state_bbox_outside_all_eligible | state_bbox_outside_all_eligible_pct | state_bbox_outside_same_class | state_bbox_outside_same_class_pct | unseen_hour_sunrise_sunset | unseen_hour_sunrise_sunset_pct | unseen_state_timezone | unseen_state_timezone_pct | unseen_sunrise_civil_twilight | unseen_sunrise_civil_twilight_pct | numeric_outside_real_minmax_cells | scope | target_class | method | hard_invalid_records | missing_nonfinite_cells | cyclical_unit_circle_violations | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2524 | 604 | 23.93 | 739 | 29.279 | 22 | 0.872 | 55 | 2.179 | 0 | 0 | 0 | FULL_TRAIN | 1 | SMOTENC | 0 | 0 | 0 | False |
| 2524 | 2412 | 95.563 | 2492 | 98.732 | 291 | 11.529 | 1248 | 49.445 | 130 | 5.151 | 1421 | FULL_TRAIN | 1 | CTGAN_EXTENDED | 0 | 0 | 0 | False |
| 9232 | 2817 | 30.513 | 2942 | 31.867 | 44 | 0.477 | 223 | 2.416 | 0 | 0 | 0 | FULL_TRAIN | 4 | SMOTENC | 0 | 0 | 0 | False |
| 9232 | 8173 | 88.529 | 8403 | 91.02 | 1226 | 13.28 | 3796 | 41.118 | 523 | 5.665 | 556 | FULL_TRAIN | 4 | CTGAN_EXTENDED | 0 | 0 | 0 | False |

| scope | target_class | ctgan_partition | real_n | synth_n | macro_ks | macro_norm_wasserstein | macro_cat_tvd | state_bbox_all_eligible_pct | unseen_daylight_pct | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | ORIGINAL_V1 | 631 | 1954 | 0.49697 | 0.32992 | 0.11139 | 95.701 | 11.105 | False |
| FULL_TRAIN | 1 | RECOVERY_ONLY | 631 | 570 | 0.50082 | 0.33368 | 0.11288 | 95.088 | 12.982 | False |
| FULL_TRAIN | 1 | EXTENDED_COMBINED | 631 | 2524 | 0.49784 | 0.33006 | 0.11094 | 95.563 | 11.529 | False |

Full-TRAIN içinde yapılan deterministik %80/%20 gerçek holdout kalibrasyonu, gerçek görünmemiş kayıtlarda dahi gözlenen State bounding-box dışına taşma oranının Severity 1 için **%0.00** ve Severity 4 için **%0.88** olduğunu göstermektedir. Bu kalibrasyon, bounding-box uyarılarının kesin coğrafi sınır ihlali değil destek tanısı olduğunu doğrular.

## 7. Diversity, Duplication & Validation Checks

| scope | target_class | method | synthetic_records | unique_feature_vectors | unique_vector_ratio_pct | exact_real_match_rows | same_class_real_match_rows | synth_synth_repeats_after_first | duplicate_group_member_rows | duplicate_rate_pct | low_support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | SMOTENC | 2524 | 2522 | 99.9208 | 1 | 1 | 2 | 4 | 0.0792 | False |
| FULL_TRAIN | 1 | CTGAN_EXTENDED | 2524 | 2524 | 100 | 0 | 0 | 0 | 0 | 0 | False |
| FULL_TRAIN | 4 | SMOTENC | 9232 | 9230 | 99.9783 | 5 | 5 | 2 | 4 | 0.0217 | False |
| FULL_TRAIN | 4 | CTGAN_EXTENDED | 9232 | 9232 | 100 | 0 | 0 | 0 | 0 | 0 | False |

| check | status |
| --- | --- |
| WORKING_DATASET_V1 locked and TASK-14A READY_FOR_TASK15 | PASS |
| TASK-15 fidelity metric unit fixtures pass (KS, WD, TVD, Corr, constants, guard) | PASS |
| FULL_TRAIN SMOTENC source checksum verified | PASS |
| FULL_TRAIN CTGAN_EXTENDED source checksum verified | PASS |
| FULL_TRAIN CTGAN_V1 source checksum verified | PASS |
| FULL_TRAIN CTGAN_RECOVERY_ONLY source checksum verified | PASS |
| FULL_TRAIN CTGAN_FIT_MEMBERSHIP source checksum verified | PASS |
| FULL_TRAIN SMOTENC and CTGAN Extended class budgets match predeclared contract | PASS |
| FOLD_1 SMOTENC source checksum verified | PASS |
| FOLD_1 CTGAN_EXTENDED source checksum verified | PASS |
| FOLD_1 CTGAN_V1 source checksum verified | PASS |
| FOLD_1 CTGAN_RECOVERY_ONLY source checksum verified | PASS |
| FOLD_1 CTGAN_FIT_MEMBERSHIP source checksum verified | PASS |
| FOLD_1 SMOTENC and CTGAN Extended class budgets match predeclared contract | PASS |
| FOLD_2 SMOTENC source checksum verified | PASS |
| FOLD_2 CTGAN_EXTENDED source checksum verified | PASS |
| FOLD_2 CTGAN_V1 source checksum verified | PASS |
| FOLD_2 CTGAN_RECOVERY_ONLY source checksum verified | PASS |
| FOLD_2 CTGAN_FIT_MEMBERSHIP source checksum verified | PASS |
| FOLD_2 SMOTENC and CTGAN Extended class budgets match predeclared contract | PASS |
| FOLD_3 SMOTENC source checksum verified | PASS |
| FOLD_3 CTGAN_EXTENDED source checksum verified | PASS |
| FOLD_3 CTGAN_V1 source checksum verified | PASS |
| FOLD_3 CTGAN_RECOVERY_ONLY source checksum verified | PASS |
| FOLD_3 CTGAN_FIT_MEMBERSHIP source checksum verified | PASS |
| FOLD_3 SMOTENC and CTGAN Extended class budgets match predeclared contract | PASS |
| All 10 required fidelity CSV tables exist | PASS |
| All 10 English 300 DPI figures exist including mandatory KDE/Histogram & Correlation Delta Matrix | PASS |
| All hard-invalid counts remain 0 across all scopes and both methods | PASS |
| All prior TASK01-14A reports, configs, scripts and requirements unchanged | PASS |
| All prior data/interim datasets, pipelines and synthetic partitions unchanged | PASS |
| All new TASK-15 table & figure checksums verified | PASS |

Exact duplicate olmaması memorization veya gizlilik riskinin sıfır olduğu anlamına gelmez. Kaynak kullanımı: `70.20s`, Peak RAM `952.90 MiB`.
