# TASK-11 — Encoding, Scaling & Temporal Feature Engineering

## 1. Executive Summary

TASK11 gerçekten çalıştırıldı. 150.000 TRAIN / 50.000 VALIDATION için 29 temel özelliğe altı cyclical özellik eklendi. Primary **35**, bağımsız No-Weather **26** pre-encoding özelliktir. Sekiz nominal alan toplam **155** one-hot sütuna genişledi; primary P1/P2 toplam **182** sütundur. TabNet representation 35 sütunda categorical ID kullanır; TabNet modeli oluşturulmadı. B0 öncelikli sınıflandırma adayı, A1 karşılaştırma adayı olarak korunuyor; bu görev classifier/scaler performans seçimi yapmaz.

## 2. Scope, Frozen Sources and Artifact Reuse

Ham CSV/full DuckDB, TEST, reconstruction truth ve academic truth açılmadı. Severity yüklenmedi; metadata SQL projection yalnız raw_row_index ve Start_Time içindir. Kaynak ve fitted imputer checksumları, exact üyelik/sıra, 150.000 academic TRAIN fit scope ve kurulu Python/sklearn/numpy/pandas/joblib sürümleri doğrulandı. 120.000 reconstruction imputer'ları kullanılmadı. TASK10 sonuçları ve tüm önceki rapor/config dosyaları byte-identical korundu. Joblib yalnız güvenilir yerel kayıt olarak yüklendi. B0/A1 parametreleri veya convergence durumları değiştirilmedi.

## 3. Temporal Feature Engineering

Kaydedilmiş Start_Time metadata üzerinden raw_row_index ile birebir eşleştirildi; timezone dönüşümü yapılmadı. Hour integer 0..23, DayOfWeek Monday=0..Sunday=6, Month 1..12. Sin/cos açıları 2π·Hour/24, 2π·DayOfWeek/7, 2π·(Month−1)/12. Her çiftin sin²+cos²≈1 koşulu, [-1,1], finite çıktı, aynı timestamp için aynı özellik ve üyelik korunumu doğrulandı. TRAIN ve VALIDATION altı temporal sütunda gerçekten **0 missing**. Start_Time, Year ve absolute timestamp model girdisi değil; altı yeni özellik mevcut dokuz sütunlu iterative imputer'a eklenmedi.

## 4. Academic Missingness Recheck

| scope | rows | features | denominator | natural | invalid | timestamp_masked | injected | temporal_missing | all_cause_missing | all_cause_missing_percentage | natural_plus_injected_percentage | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TRAIN_35_PRE_IMPUTATION_MEASURED | 150000 | 35 | 5250000 | 211695 | 0.0 | 566379.0 | 124546 | 0.0 | 902620.0 | 17.192761904761905 | 6.40459 | MEASURED_DEVELOPMENT_VIEW |
| VALIDATION_35_PRE_IMPUTATION_MEASURED | 50000 | 35 | 1750000 | 12918 | 0.0 | 217679.0 | 0 | 0.0 | 230597.0 | 13.176971428571429 | 0.738171 | MEASURED_DEVELOPMENT_VIEW |
| TRAIN_VALIDATION_35_PRE_IMPUTATION_MEASURED | 200000 | 35 | 7000000 | 224613 | 0.0 | 784058.0 | 124546 | 0.0 | 1133217.0 | 16.188814285714287 | 4.98799 | MEASURED_DEVELOPMENT_ONLY |
| WHOLE_WORKING_29_PRE_ENGINEERING_PRIOR_AGGREGATE | 250000 | 29 | 7250000 | 237954 | NOT_MEASURED | NOT_MEASURED | 124546 | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | 5 | PASS_PRESERVED |
| WHOLE_WORKING_35_CONDITIONAL_TEST_TEMPORAL_UNMEASURED | 250000 | 35 | 8750000 | 237954 | NOT_MEASURED | NOT_MEASURED | 124546 | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | 4.14286 | CONDITIONAL_4.142857_PERCENT_BELOW_5; WHOLE35_COMPLIANCE_PENDING |

Natural, invalid, timestamp-masked ve injected nedenler ayrı sayıldı; gelişim görünümü imputation **öncesidir**. Bütün 29-feature çalışma verisi için önceden ölçülmüş aggregate 362.500/7.250.000=%5 PASS korunur. Whole-working 35-feature için 362.500/8.750.000=%4,142857 hesabı, TEST'te de altı temporal özelliğin tam gözlendiği **koşuluna bağlıdır**. TEST açılmadığından bütün 35-feature veri ölçülmüş/PASS ilan edilmedi. Gelişim verisi için temporal missingness sıfır ölçüldü; TEST için NOT_MEASURED. Kriter %5 ise koşullu oran altında kalır; 75.000 ilave hücre maskelenmedi. İmputation sonrası sıfır eksik olması pre-imputation akademik kriterin yerine geçmez.

## 5. Categorical Vocabulary and Unknown Categories

Sekiz kategorinin observed TRAIN cardinality/frequency/mode bilgileri, count<10 rare kategori sayıları kaydedildi. Ana akış literal etiketleri korur. Strip + casefold yalnız TRAIN üzerinde tanısal eşdeğerlik adayları/collision riskleri için hesaplandı; **NOT_APPLIED**. Clear/Fair birleştirilmedi. TASK10 raporunda bildirilen Calm/CALM ve Clear/Fair uyuşmazlığı exact-label mode transferinin sınırını gösterir; eski truth açılmadı ve benchmark yeniden hesaplanmadı. Validation yalnız TRAIN sözlüğüne göre diagnostic transform için kullanıldı.

| feature | unknown_validation_rows | unknown_validation_percentage | unknown_distinct_categories | unknown_labels |
| --- | --- | --- | --- | --- |
| State | 0 | 0 | 0 | [] |
| Timezone | 0 | 0 | 0 | [] |
| Wind_Direction | 0 | 0 | 0 | [] |
| Weather_Condition | 4 | 0.008 | 4 | ["Blowing Dust", "Drizzle and Fog", "Snow and Sleet", "Snow and Sleet / Windy"] |
| Sunrise_Sunset | 0 | 0 | 0 | [] |
| Civil_Twilight | 0 | 0 | 0 | [] |
| Nautical_Twilight | 0 | 0 | 0 | [] |
| Astronomical_Twilight | 0 | 0 | 0 | [] |

TRAIN kategori frekansları data/interim/feature_engineering/train_category_frequencies.json, normalizasyon adayları category_normalization_audit.csv içindedir. Unknown sayıları attribute bazlıdır; satırların toplamı benzersiz kişi/kayıt sayısı değildir.

## 6. Boolean and One-Hot Encoding

12 Boolean False=0/True=1 olarak encode edildi; fractional/missing/geçersiz değer yok. Bump, Roundabout, Traffic_Calming korundu. Boolean alanlara continuous scaling uygulanmadı. OneHotEncoder TRAIN-only fit, handle_unknown='ignore', drop=None, sparse_output=True; B0/A1 aynı vocabulary ve deterministik sütun sırasını kullanır. Unknown etiket yalnız ilgili attribute'un one-hot bloğunda all-zero olur, tüm satır sıfırlanmaz. Her attribute category mapping, gerçek sütun sayısı ve unknown oranı encoding_feature_mapping.csv dosyasındadır. [OneHotEncoder API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html).

## 7. TabNet Embedding Contract

P3_TABNET ayrı dense float64 matristir: ilk nominal alanlar integral category ID, sonra Boolean, scaled numerical ve unscaled cyclical. Unknown ID=0, known=1..K; cat_dims=K+1, cat_idxs sıfır tabanlı gerçek categorical sütun konumlarıdır. Matris dtype'ı ortak float64 olsa da kategori hücreleri integral ve [0,cat_dim) aralığındadır. Nominal ID'ler scale edilmez ve sıralı ölçüm sayılmaz. Kategorik/numeric feature order ve cat_idxs/cat_dims representation manifestindedir. Bu görev TabNet oluşturmadı/eğitmedi.

## 8. Scaling and Zero-IQR Fallback

Scaling imputation sonrası her dalın 150.000 TRAIN verisinde öğrenildi. StandardScaler population variance (**ddof=0**) kullanır; TASK10 reconstruction sample STD (**ddof=1**) ile farklı amaç/semantiktedir. Robust-IQR center median, denominator Q3−Q1. Özel policy: IQR<=1e-12 ise StandardScaler **mean ve population STD**; tamamen sabit sütunda denominator=1. Bu sklearn RobustScaler default zero-scale davranışı değildir; ikisinin denominator değerleri ayrı sütunlarda raporlandı. B0/A1 sonrası IQR yeniden ölçüldü; eski zero-IQR varsayımı doğrudan kopyalanmadı.

| method_id | feature | IQR | zero_or_small_IQR | constant | policy | fitted_center | effective_denominator | sklearn_robust_default_denominator |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | Start_Lat | 6.72016 | False | False | ROBUST_IQR | 35.8709 | 6.72016 | 6.72016 |
| MVI-B0 | Start_Lng | 36.5301 | False | False | ROBUST_IQR | -91.0244 | 36.5301 | 36.5301 |
| MVI-B0 | Temperature(F) | 0 | True | False | STANDARD_FALLBACK | 62.3794 | 11.0835 | 1 |
| MVI-B0 | Wind_Chill(F) | 0 | True | False | STANDARD_FALLBACK | 53.5389 | 9.52 | 1 |
| MVI-B0 | Humidity(%) | 0 | True | False | STANDARD_FALLBACK | 67.2568 | 13.4545 | 1 |
| MVI-B0 | Pressure(in) | 0 | True | False | STANDARD_FALLBACK | 29.8942 | 0.48328 | 1 |
| MVI-B0 | Visibility(mi) | 0 | True | False | STANDARD_FALLBACK | 9.67836 | 1.74083 | 1 |
| MVI-B0 | Wind_Speed(mph) | 0 | True | False | STANDARD_FALLBACK | 7.37651 | 3.32151 | 1 |
| MVI-B0 | Precipitation(in) | 0 | True | False | STANDARD_FALLBACK | 0.00262567 | 0.0730466 | 1 |
| MVI-A1 | Start_Lat | 6.72016 | False | False | ROBUST_IQR | 35.8709 | 6.72016 | 6.72016 |
| MVI-A1 | Start_Lng | 36.5301 | False | False | ROBUST_IQR | -91.0244 | 36.5301 | 36.5301 |
| MVI-A1 | Temperature(F) | 10.712 | False | False | ROBUST_IQR | 62.1 | 10.712 | 10.712 |
| MVI-A1 | Wind_Chill(F) | 12.3579 | False | False | ROBUST_IQR | 60.4829 | 12.3579 | 12.3579 |
| MVI-A1 | Humidity(%) | 9.45862 | False | False | ROBUST_IQR | 66.0519 | 9.45862 | 9.45862 |
| MVI-A1 | Pressure(in) | 0.293518 | False | False | ROBUST_IQR | 29.8464 | 0.293518 | 0.293518 |
| MVI-A1 | Visibility(mi) | 1.01862 | False | False | ROBUST_IQR | 9.20155 | 1.01862 | 1.01862 |
| MVI-A1 | Wind_Speed(mph) | 1.27515 | False | False | ROBUST_IQR | 8.06864 | 1.27515 | 1.27515 |
| MVI-A1 | Precipitation(in) | 0.0174579 | False | False | ROBUST_IQR | 0.016577 | 0.0174579 | 0.0174579 |

Finite ve inverse_transform round-trip gerçek TRAIN/VALIDATION üzerinde kontrol edildi. Boolean, one-hot, categorical ID ve altı cyclical özellik yeniden ölçeklenmez. LightGBM orijinal-unit imputed sayıları kullanır. Robust+fallback scale-sensitive modeller için öncelikli tasarım adayıdır; Standard karşılaştırma olarak korunur, classifier puanıyla seçim yapılmadı. [StandardScaler API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [RobustScaler API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html). Kurulu sklearn 1.9.1 introspection ve fixture ile doğrulandı; linked stable doküman farklı güncel sürüme ait olabilir.

## 9. Suspicious Wind Sensitivity

| method_id | diagnostic | raw_row_index | condition | rows | observed_wind_value | mean | STD_population | median | Q1 | Q3 | IQR | standard_denominator | robust_fallback_denominator |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | SENSITIVITY_ONLY_NOT_APPLIED | 2638812 | MAIN_INCLUDE_703.1 | 150000 | 703.1 | 7.37651 | 3.32151 | 7 | 7 | 7 | 0 | 3.32151 | 3.32151 |
| MVI-B0 | SENSITIVITY_ONLY_NOT_APPLIED | 2638812 | EXCLUDE_ONE_OBSERVATION_DIAGNOSTIC | 149999 | 703.1 | 7.37187 | 2.79385 | 7 | 7 | 7 | 0 | 2.79385 | 2.79385 |
| MVI-A1 | SENSITIVITY_ONLY_NOT_APPLIED | 2638812 | MAIN_INCLUDE_703.1 | 150000 | 703.1 | 8.19305 | 3.49647 | 8.06864 | 7.47868 | 8.75383 | 1.27515 | 3.49647 | 1.27515 |
| MVI-A1 | SENSITIVITY_ONLY_NOT_APPLIED | 2638812 | EXCLUDE_ONE_OBSERVATION_DIAGNOSTIC | 149999 | 703.1 | 8.18841 | 3.00101 | 8.06864 | 7.47868 | 8.75382 | 1.27514 | 3.00101 | 1.27514 |

703,1 mph raw_row_index=2638812 ana TRAIN verisinde aynen korundu. Bu tek gözlemi geçici hesap dışında bırakmanın mean/population STD/median/IQR/denominator etkisi her imputed dalda ölçüldü. Tanı amaçlı exclusion yeni cleaned dataset, yeni imputer veya kalıcı filtre üretmedi; değerin fiziksel doğruluğu doğrulanmış sayılmıyor.

## 10. Model-specific Representations and No-Weather Isolation

| feature_set | method_id | partition | representation | scaler | input_features | actual_transform_execution_method | rows | output_features | matrix_shape | dtype | format | nonzero_values | density | measured_matrix_buffer_bytes | memory_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIMARY | MVI-B0 | TRAIN | P1_PERCEPTRON | ROBUST_FALLBACK | 35 | MVI-B0 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3485231 | 0.127664 | 42422776 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | TRAIN | P1_PERCEPTRON | STANDARD | 35 | MVI-B0 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3485240 | 0.127664 | 42422884 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | TRAIN | P2_LIGHTGBM | NONE | 35 | MVI-B0 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3336055 | 0.1222 | 40632664 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | TRAIN | P3_TABNET | ROBUST_FALLBACK | 35 | MVI-B0 | 150000 | 35 | (150000, 35) | float64 | DENSE | 3485231 | 0.663854 | 42000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | TRAIN | P3_TABNET | STANDARD | 35 | MVI-B0 | 150000 | 35 | (150000, 35) | float64 | DENSE | 3485240 | 0.663855 | 42000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | VALIDATION | P1_PERCEPTRON | ROBUST_FALLBACK | 35 | MVI-B0 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1157621 | 0.127211 | 14091456 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | VALIDATION | P1_PERCEPTRON | STANDARD | 35 | MVI-B0 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1157622 | 0.127211 | 14091468 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | VALIDATION | P2_LIGHTGBM | NONE | 35 | MVI-B0 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1104546 | 0.121379 | 13454556 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | VALIDATION | P3_TABNET | ROBUST_FALLBACK | 35 | MVI-B0 | 50000 | 35 | (50000, 35) | float64 | DENSE | 1157621 | 0.661498 | 14000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-B0 | VALIDATION | P3_TABNET | STANDARD | 35 | MVI-B0 | 50000 | 35 | (50000, 35) | float64 | DENSE | 1157622 | 0.661498 | 14000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | TRAIN | P1_PERCEPTRON | ROBUST_FALLBACK | 35 | MVI-A1 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3484710 | 0.127645 | 42416524 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | TRAIN | P1_PERCEPTRON | STANDARD | 35 | MVI-A1 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3485240 | 0.127664 | 42422884 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | TRAIN | P2_LIGHTGBM | NONE | 35 | MVI-A1 | 150000 | 182 | (150000, 182) | float64 | CSR_SPARSE | 3457139 | 0.126635 | 42085672 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | TRAIN | P3_TABNET | ROBUST_FALLBACK | 35 | MVI-A1 | 150000 | 35 | (150000, 35) | float64 | DENSE | 3484710 | 0.663754 | 42000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | TRAIN | P3_TABNET | STANDARD | 35 | MVI-A1 | 150000 | 35 | (150000, 35) | float64 | DENSE | 3485240 | 0.663855 | 42000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | VALIDATION | P1_PERCEPTRON | ROBUST_FALLBACK | 35 | MVI-A1 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1157621 | 0.127211 | 14091456 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | VALIDATION | P1_PERCEPTRON | STANDARD | 35 | MVI-A1 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1157622 | 0.127211 | 14091468 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | VALIDATION | P2_LIGHTGBM | NONE | 35 | MVI-A1 | 50000 | 182 | (50000, 182) | float64 | CSR_SPARSE | 1130238 | 0.124202 | 13762860 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | VALIDATION | P3_TABNET | ROBUST_FALLBACK | 35 | MVI-A1 | 50000 | 35 | (50000, 35) | float64 | DENSE | 1157621 | 0.661498 | 14000000 | Actual array/CSR buffers; excludes Python object overhead |
| PRIMARY | MVI-A1 | VALIDATION | P3_TABNET | STANDARD | 35 | MVI-A1 | 50000 | 35 | (50000, 35) | float64 | DENSE | 1157622 | 0.661498 | 14000000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | TRAIN | P1_PERCEPTRON | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135231 | 0.175739 | 26222776 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | TRAIN | P1_PERCEPTRON | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135231 | 0.175739 | 26222776 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | TRAIN | P1_PERCEPTRON | STANDARD | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135240 | 0.17574 | 26222884 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | TRAIN | P1_PERCEPTRON | STANDARD | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135240 | 0.17574 | 26222884 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | TRAIN | P2_LIGHTGBM | NONE | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135240 | 0.17574 | 26222884 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | TRAIN | P2_LIGHTGBM | NONE | 26 | SHARED_INDEPENDENT | 150000 | 81 | (150000, 81) | float64 | CSR_SPARSE | 2135240 | 0.17574 | 26222884 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | TRAIN | P3_TABNET | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 150000 | 26 | (150000, 26) | float64 | DENSE | 2135231 | 0.547495 | 31200000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | TRAIN | P3_TABNET | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 150000 | 26 | (150000, 26) | float64 | DENSE | 2135231 | 0.547495 | 31200000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | TRAIN | P3_TABNET | STANDARD | 26 | SHARED_INDEPENDENT | 150000 | 26 | (150000, 26) | float64 | DENSE | 2135240 | 0.547497 | 31200000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | TRAIN | P3_TABNET | STANDARD | 26 | SHARED_INDEPENDENT | 150000 | 26 | (150000, 26) | float64 | DENSE | 2135240 | 0.547497 | 31200000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | VALIDATION | P1_PERCEPTRON | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707625 | 0.174722 | 8691504 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | VALIDATION | P1_PERCEPTRON | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707625 | 0.174722 | 8691504 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | VALIDATION | P1_PERCEPTRON | STANDARD | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707626 | 0.174722 | 8691516 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | VALIDATION | P1_PERCEPTRON | STANDARD | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707626 | 0.174722 | 8691516 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | VALIDATION | P2_LIGHTGBM | NONE | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707626 | 0.174722 | 8691516 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | VALIDATION | P2_LIGHTGBM | NONE | 26 | SHARED_INDEPENDENT | 50000 | 81 | (50000, 81) | float64 | CSR_SPARSE | 707626 | 0.174722 | 8691516 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | VALIDATION | P3_TABNET | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 50000 | 26 | (50000, 26) | float64 | DENSE | 707625 | 0.544327 | 10400000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | VALIDATION | P3_TABNET | ROBUST_FALLBACK | 26 | SHARED_INDEPENDENT | 50000 | 26 | (50000, 26) | float64 | DENSE | 707625 | 0.544327 | 10400000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-B0 | VALIDATION | P3_TABNET | STANDARD | 26 | SHARED_INDEPENDENT | 50000 | 26 | (50000, 26) | float64 | DENSE | 707626 | 0.544328 | 10400000 | Actual array/CSR buffers; excludes Python object overhead |
| NO_WEATHER | MVI-A1 | VALIDATION | P3_TABNET | STANDARD | 26 | SHARED_INDEPENDENT | 50000 | 26 | (50000, 26) | float64 | DENSE | 707626 | 0.544328 | 10400000 | Actual array/CSR buffers; excludes Python object overhead |

P1/P2 CSR sparse, P3 dense; tüm shape/density/buffer bytes gerçek oluşturulmuş matrislerden ölçüldü. Buffer memory Python object ve süreç toplam RAM'ini kapsamaz. Gereksiz full matrix kopyaları diske yazılmadı; on-demand API: `feature_engineering_io.load_pipeline(method, feature_set).transform(features, start_times, kind, scaler)`. P2 scale etmez; P1/P3 Robust+fallback varsayılan, Standard alternatifi sunar.

No-Weather 20 temel sütundan doğrudan bağımsız imputation/encoding/scaling öğrenir; ana dalın doldurulmuş weather verisini kullanmaz. İki coordinate sütununda eksik olmadığı gerçekten doğrulandı; B0/A1 etiketleri aynı independent kontrolü paylaşır, iki ayrı weather-temelli No-Weather fit gibi sunulmaz. Girdi weather hücreleri değiştirildiğinde No-Weather çıktı invariance gerçek veri ve fixture ile test edildi. Tüm lineage çıktı konumları, kaynak attribute'ları ve işlemleri feature_lineage.json içindedir. Temporal CV sırasında bu full-TRAIN fitted bileşenler kullanılmamalı, her fold-train üzerinde yeniden öğrenilmelidir.

## 11. Synthetic Input Preparation Contract

configs/synthetic_input_schema.json yalnız schema sözleşmesidir. SMOTENC: scaled continuous dokuz numeric, categorical/Boolean açık index listesi ve inverse_transform/domain kontrolü. CTGAN: orijinal-unit numeric, categorical/Boolean açık discrete_columns. Hour 0..23, weekday 0..6 ve Month 1..12 izinli ayrık helper alanlardır; nihai 35 özelliğe ek sayılmaz. Sin/cos çiftleri bağımsız interpolasyonla üretilmez, sentetik discrete component'ten yeniden türetilir ve unit-circle doğrulanır. Severity yalnız resampling target veya conditional generation; model feature değildir. Imputed weather gerçek ölçüm olarak sunulmaz; natural/timestamp/injected provenance referansları ve imputer method kimliği korunmalıdır. SMOTENC/CTGAN veya herhangi bir synthetic generation çalıştırılmadı.

## 12. Validation and Resource Usage

180 otomatik kontrol PASS; 0 FAIL. Altı deterministik fixture PASS. Encoder/scaler joblib hash'leri validation transform öncesi/sonrası eşit; hiçbir validation fit yok. Kaynaklar ve önceki deneyler korunmuş durumda.

| check | status |
| --- | --- |
| Locked WORKING_DATASET_V1 and TASK10 READY_FOR_TASK11 | PASS |
| Installed OneHotEncoder supports sparse_output and unknown handling | PASS |
| Prepared input, metadata, provenance and injection mask checksums verified without truth | PASS |
| TRAIN/VALIDATION sizes, disjoint unique memberships and exact 29-column order | PASS |
| TRAIN metadata links one-to-one with unchanged membership | PASS |
| TRAIN temporal missingness measured zero, finite and [-1,1] | PASS |
| TRAIN cyclical unit circles and identical timestamp invariance | PASS |
| VALIDATION metadata links one-to-one with unchanged membership | PASS |
| VALIDATION temporal missingness measured zero, finite and [-1,1] | PASS |
| VALIDATION cyclical unit circles and identical timestamp invariance | PASS |
| TRAIN pre-imputation null count equals disjoint provenance causes | PASS |
| VALIDATION pre-imputation null count equals disjoint provenance causes | PASS |
| 29-feature PASS preserved; 35-feature whole-working result explicitly conditional, no TEST read | PASS |
| Six behavioral fixtures: time, unknown IDs, Boolean, zero-IQR, constants, isolation | PASS |
| Primary 35 / No-Weather 26 feature sets match TASK04 policy | PASS |
| No target, absolute time, year, provenance, audit or leakage columns in model features | PASS |
| Independent No-Weather fit sees only 20 non-weather columns | PASS |
| MVI-B0 frozen imputer scope, feature order, versions and source identity verified | PASS |
| MVI-B0 frozen imputer membership checksum and order match academic TRAIN | PASS |
| MVI-B0 loaded imputer parameters match frozen record | PASS |
| MVI-B0 TRAIN frozen transform preserves observed cells and valid completed values | PASS |
| MVI-B0 VALIDATION frozen transform preserves observed cells and valid completed values | PASS |
| PRIMARY MVI-B0 Boolean 0/1; rare flags retained | PASS |
| PRIMARY MVI-B0 Start_Lat TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lat VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lat TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lat VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lng TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lng VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lng TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Start_Lng VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Temperature(F) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Temperature(F) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Temperature(F) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Temperature(F) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Chill(F) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Chill(F) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Chill(F) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Chill(F) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Humidity(%) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Humidity(%) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Humidity(%) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Humidity(%) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Pressure(in) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Pressure(in) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Pressure(in) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Pressure(in) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Visibility(mi) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Visibility(mi) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Visibility(mi) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Visibility(mi) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Speed(mph) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Speed(mph) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Speed(mph) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Wind_Speed(mph) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Precipitation(in) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Precipitation(in) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-B0 Precipitation(in) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 Precipitation(in) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-B0 TRAIN P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-B0 TRAIN P1_PERCEPTRON STANDARD shape and finite | PASS |
| PRIMARY MVI-B0 TRAIN P2_LIGHTGBM NONE shape and finite | PASS |
| PRIMARY MVI-B0 TRAIN P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-B0 TRAIN P3_TABNET STANDARD shape and finite | PASS |
| PRIMARY MVI-B0 VALIDATION P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-B0 VALIDATION P1_PERCEPTRON STANDARD shape and finite | PASS |
| PRIMARY MVI-B0 VALIDATION P2_LIGHTGBM NONE shape and finite | PASS |
| PRIMARY MVI-B0 VALIDATION P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-B0 VALIDATION P3_TABNET STANDARD shape and finite | PASS |
| PRIMARY MVI-B0 validation transforms cannot refit vocabulary/scalers | PASS |
| PRIMARY MVI-B0 State unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Timezone unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Wind_Direction unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Weather_Condition unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Sunrise_Sunset unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Civil_Twilight unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Nautical_Twilight unknown category all-zero OHE block | PASS |
| PRIMARY MVI-B0 Astronomical_Twilight unknown category all-zero OHE block | PASS |
| MVI-B0 suspicious observed wind 703.1 preserved | PASS |
| MVI-A1 frozen imputer scope, feature order, versions and source identity verified | PASS |
| MVI-A1 frozen imputer membership checksum and order match academic TRAIN | PASS |
| MVI-A1 loaded imputer parameters match frozen record | PASS |
| MVI-A1 TRAIN frozen transform preserves observed cells and valid completed values | PASS |
| MVI-A1 VALIDATION frozen transform preserves observed cells and valid completed values | PASS |
| PRIMARY MVI-A1 Boolean 0/1; rare flags retained | PASS |
| B0/A1 exact same categorical vocabulary and transformed column ordering | PASS |
| PRIMARY MVI-A1 Start_Lat TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lat VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lat TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lat VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lng TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lng VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lng TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Start_Lng VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Temperature(F) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Temperature(F) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Temperature(F) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Temperature(F) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Chill(F) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Chill(F) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Chill(F) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Chill(F) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Humidity(%) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Humidity(%) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Humidity(%) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Humidity(%) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Pressure(in) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Pressure(in) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Pressure(in) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Pressure(in) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Visibility(mi) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Visibility(mi) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Visibility(mi) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Visibility(mi) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Speed(mph) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Speed(mph) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Speed(mph) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Wind_Speed(mph) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Precipitation(in) TRAIN STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Precipitation(in) VALIDATION STANDARD finite/invertible | PASS |
| PRIMARY MVI-A1 Precipitation(in) TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 Precipitation(in) VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| PRIMARY MVI-A1 TRAIN P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-A1 TRAIN P1_PERCEPTRON STANDARD shape and finite | PASS |
| PRIMARY MVI-A1 TRAIN P2_LIGHTGBM NONE shape and finite | PASS |
| PRIMARY MVI-A1 TRAIN P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-A1 TRAIN P3_TABNET STANDARD shape and finite | PASS |
| PRIMARY MVI-A1 VALIDATION P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-A1 VALIDATION P1_PERCEPTRON STANDARD shape and finite | PASS |
| PRIMARY MVI-A1 VALIDATION P2_LIGHTGBM NONE shape and finite | PASS |
| PRIMARY MVI-A1 VALIDATION P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| PRIMARY MVI-A1 VALIDATION P3_TABNET STANDARD shape and finite | PASS |
| PRIMARY MVI-A1 validation transforms cannot refit vocabulary/scalers | PASS |
| PRIMARY MVI-A1 State unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Timezone unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Wind_Direction unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Weather_Condition unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Sunrise_Sunset unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Civil_Twilight unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Nautical_Twilight unknown category all-zero OHE block | PASS |
| PRIMARY MVI-A1 Astronomical_Twilight unknown category all-zero OHE block | PASS |
| MVI-A1 suspicious observed wind 703.1 preserved | PASS |
| No-Weather actual-data transform invariant to all weather cells being altered | PASS |
| NO_WEATHER SHARED_INDEPENDENT Boolean 0/1; rare flags retained | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lat TRAIN STANDARD finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lat VALIDATION STANDARD finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lat TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lat VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lng TRAIN STANDARD finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lng VALIDATION STANDARD finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lng TRAIN ROBUST_FALLBACK finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT Start_Lng VALIDATION ROBUST_FALLBACK finite/invertible | PASS |
| NO_WEATHER SHARED_INDEPENDENT TRAIN P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT TRAIN P1_PERCEPTRON STANDARD shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT TRAIN P2_LIGHTGBM NONE shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT TRAIN P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT TRAIN P3_TABNET STANDARD shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT VALIDATION P1_PERCEPTRON ROBUST_FALLBACK shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT VALIDATION P1_PERCEPTRON STANDARD shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT VALIDATION P2_LIGHTGBM NONE shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT VALIDATION P3_TABNET ROBUST_FALLBACK shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT VALIDATION P3_TABNET STANDARD shape and finite | PASS |
| NO_WEATHER SHARED_INDEPENDENT validation transforms cannot refit vocabulary/scalers | PASS |
| NO_WEATHER SHARED_INDEPENDENT State unknown category all-zero OHE block | PASS |
| NO_WEATHER SHARED_INDEPENDENT Timezone unknown category all-zero OHE block | PASS |
| NO_WEATHER SHARED_INDEPENDENT Sunrise_Sunset unknown category all-zero OHE block | PASS |
| NO_WEATHER SHARED_INDEPENDENT Civil_Twilight unknown category all-zero OHE block | PASS |
| NO_WEATHER SHARED_INDEPENDENT Nautical_Twilight unknown category all-zero OHE block | PASS |
| NO_WEATHER SHARED_INDEPENDENT Astronomical_Twilight unknown category all-zero OHE block | PASS |
| No-Weather numerical inputs complete before imputation; B0/A1 labels share an independent control | PASS |
| Synthetic schema categorical index specification exactly matches columns | PASS |
| PRIMARY MVI-B0 saved pipeline reload and transform works | PASS |
| PRIMARY MVI-A1 saved pipeline reload and transform works | PASS |
| NO_WEATHER MVI-B0 saved pipeline reload and transform works | PASS |
| NO_WEATHER MVI-A1 saved pipeline reload and transform works | PASS |
| All twelve tables, five configs and eight English 300-DPI figures exist | PASS |
| All prior reports/configs including TASK10 metrics/manifests remain byte-identical | PASS |
| All prior data, masks, frozen imputers and unread TEST/truth file stats unchanged | PASS |
| Prepared source checksums remain unchanged after all transforms | PASS |
| Every new fitted artifact checksum verified | PASS |

Kaynak ölçümü (tek controller process; preprocessing, tablo/grafik üretimini içerir; raporun son küçük yazımlarından hemen önce örneklenir):

```json
{
  "execution_seconds": 42.913,
  "peak_process_ram_bytes": 683139072,
  "peak_process_ram_mib": 651.49,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
```

Method-specific peak RAM ayrı ölçülmedi: NOT_MEASURED; controller peak herhangi bir yönteme mal edilmedi. Öğrenilmiş bileşen ve imputer transform süreleri SUMMARY.timings alanındadır. Model training, yeni injection ve TEST performansı yok.

## 13. Presentation Materials

Sekiz İngilizce 300 DPI PNG reports/figures/encoding_scaling/ klasöründe. Gerçek TRAIN satırlarında encoding/scaling öncesi/sonrası örnekler presentation_preprocessing_examples.csv içindedir; nan/pd.NA önceki hücrenin eksik olduğunu gösterir. Yedi hocanın sorusuna EN/TR kısa cevaplar TASK_11_PRESENTATION_NOTES.md dosyasındadır. 12 zorunlu CSV tablo ve beş config oluşturuldu.

## 14. Limitations and Final Status

**COMPLETE_WITH_WARNINGS — READY_FOR_TASK12.** A1 academic convergence uyarısı devam ediyor; imputer yeniden fit edilmedi. Literal kategori drift'i korunuyor; normalization tanısı uygulanmış standardizasyon değildir. Whole-working 35-feature %4,142857 oranı koşullu; akademik bütün 35-feature compliance PENDING. Scaling adayları model performansı üzerinden seçilmedi. Bütün classifier/synthetic aşamalar sonraya bırakıldı. TASK12 başlatılmadı.
