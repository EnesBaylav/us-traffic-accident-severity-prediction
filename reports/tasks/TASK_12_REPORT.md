# TASK-12 — Reproducible & Leakage-Safe Preprocessing Pipeline

## 1. Executive Summary

Ortak pipeline gerçekten çalıştırıldı. Dört full-TRAIN varyantı, altı gerçek fold preprocessing smoke pipeline'ı doğrulandı. B0 üç fold, A1 bir fold; C0 bağımsız No-Weather ve C1 guarded-original ayrıca ilk fold'da fit/transform edildi. Önceki analizler/grafikler/deneyler tekrar çalıştırılmadı. Full-TRAIN P0/P1/C0 TASK11 bileşenlerini kullandı; C1 ve fold'lar fresh öğrendi. 191 kontrol ve 13 fixture PASS. Durum **COMPLETE_WITH_WARNINGS / READY_FOR_TASK13**; TASK13'e geçilmedi.

## 2. Scope and Source Integrity

Yalnız manifest kayıtlı academic-injected TRAIN, original guarded TRAIN/VALIDATION, TRAIN class-support metadata, mevcut frozen maskeler ve TRAIN ile eşleşen strict incident group anahtarları kullanıldı. Ham CSV, full DuckDB, TEST, academic/reconstruction truth açılmadı. Severity yalnız TRAIN class-support ve separate generator target contract için yüklendi; hiçbir predictor listesinde yok. Önceki TASK01–11 rapor/config/kod SHA ve veri/frozen model dosya stat'ları korundu. 35-feature whole-working academic compliance mevcut conditional/PENDING durumunda kaldı. Hiçbir classifier, Optuna, SMOTENC veya CTGAN çalıştırılmadı.

## 3. Unified API and Stage Contracts

`UnifiedPreprocessor(config, FitContext)` ile fresh instance; `.fit(PreparedBatch)` yalnız context'teki exact fit üyeliği/sırası ve doğru TRAIN rolünü kabul eder. `.transform()`, `.transform_mixed_type()`, `.transform_completed_mixed_type()`, `.save()/.load()`, `.get_feature_names()` ve `.get_fit_provenance()` kullanılır. `prepare_raw_records` mevcut deterministic_preparation.prepare adaptörüdür; raw dosya okumaz. Gerçek bu görev girdileri önceden quality/timestamp guard uygulanmış frozen kaynaklardır; bu stateless adımlar tekrar çalıştırılmaz. RAW/GUARDED/ACADEMIC_INJECTED/COMPLETED_MIXED farklı tip/stage yollarıdır. Completed mixed veri imputer veya raw timestamp guard'a geri sokulmaz. Geçersiz sütun, role, source view veya aşama açık hata üretir. Koruma workflow/API düzeyindedir; düşmanca Python koduna karşı OS sandbox iddiası değildir.

## 4. Pipeline Variants and Actual Fit Scope

| pipeline_id | variant | feature_set | imputation | source_view | fit_scope | fold_id | fit_rows | evaluation_rows | components_execution | fit_membership_sha256 | fit_start | fit_end | convergence | warnings | onehot_columns | tabnet_columns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0_PRIMARY_B0__FULL_TRAIN | P0_PRIMARY_B0 | PRIMARY | MVI-B0 | ACADEMIC_INJECTED | FULL_TRAIN | NOT_APPLICABLE | 150000 | 50000 | REUSED_FROZEN_TASK11_COMPONENTS | 316a590c4f8eac3039fcdc707510eaad93ecdf4674303a8416fc13e845395f90 | 2016-02-09 08:06:39 | 2020-04-30 23:35:07 | NOT_APPLICABLE_MEDIAN_MODE | [] | 182 | 35 |
| P1_PRIMARY_A1__FULL_TRAIN | P1_PRIMARY_A1 | PRIMARY | MVI-A1 | ACADEMIC_INJECTED | FULL_TRAIN | NOT_APPLICABLE | 150000 | 50000 | REUSED_FROZEN_TASK11_COMPONENTS | 316a590c4f8eac3039fcdc707510eaad93ecdf4674303a8416fc13e845395f90 | 2016-02-09 08:06:39 | 2020-04-30 23:35:07 | NOT_CONVERGED_MAX_ITER | [{"category": "ConvergenceWarning", "message": "[IterativeImputer] Early stopping criterion not reached."}] | 182 | 35 |
| C0_NO_WEATHER__FULL_TRAIN | C0_NO_WEATHER | NO_WEATHER | MVI-B0 | ACADEMIC_INJECTED | FULL_TRAIN | NOT_APPLICABLE | 150000 | 50000 | REUSED_FROZEN_TASK11_COMPONENTS | 316a590c4f8eac3039fcdc707510eaad93ecdf4674303a8416fc13e845395f90 | 2016-02-09 08:06:39 | 2020-04-30 23:35:07 | NOT_APPLICABLE_INDEPENDENT_MODE | [] | 81 | 26 |
| C1_GUARDED_B0__FULL_TRAIN | C1_GUARDED_B0 | PRIMARY | MVI-B0 | GUARDED_ORIGINAL | FULL_TRAIN | NOT_APPLICABLE | 150000 | 50000 | FRESH_AUTHORIZED_TRAIN_FIT | 316a590c4f8eac3039fcdc707510eaad93ecdf4674303a8416fc13e845395f90 | 2016-02-09 08:06:39 | 2020-04-30 23:35:07 | NOT_APPLICABLE_MEDIAN_MODE | [] | 182 | 35 |
| P0_PRIMARY_B0__FOLD_1 | P0_PRIMARY_B0 | PRIMARY | MVI-B0 | ACADEMIC_INJECTED | FOLD_TRAIN | FOLD_1 | 60000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | dabdbd2d0f8e1251fc2a71b384743ed9ed3132bfed2568e62657b35a3c5c1f27 | 2016-02-09 08:06:39 | 2018-03-26 03:37:17 | NOT_APPLICABLE_MEDIAN_MODE | [] | 153 | 35 |
| P0_PRIMARY_B0__FOLD_2 | P0_PRIMARY_B0 | PRIMARY | MVI-B0 | ACADEMIC_INJECTED | FOLD_TRAIN | FOLD_2 | 90000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | 963371770f5d67589847068479f79247705a348d38f7159668b9fbd389f3a6a1 | 2016-02-09 08:06:39 | 2018-12-19 10:44:33 | NOT_APPLICABLE_MEDIAN_MODE | [] | 154 | 35 |
| P0_PRIMARY_B0__FOLD_3 | P0_PRIMARY_B0 | PRIMARY | MVI-B0 | ACADEMIC_INJECTED | FOLD_TRAIN | FOLD_3 | 120000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | e8b1fe2e0f88e038f70e4fc609f76ed89e37540e4d0db856823e146586a0b861 | 2016-02-09 08:06:39 | 2019-09-20 09:09:00 | NOT_APPLICABLE_MEDIAN_MODE | [] | 172 | 35 |
| P1_PRIMARY_A1__FOLD_1 | P1_PRIMARY_A1 | PRIMARY | MVI-A1 | ACADEMIC_INJECTED | FOLD_TRAIN | FOLD_1 | 60000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | dabdbd2d0f8e1251fc2a71b384743ed9ed3132bfed2568e62657b35a3c5c1f27 | 2016-02-09 08:06:39 | 2018-03-26 03:37:17 | NOT_CONVERGED_MAX_ITER | [{"category": "ConvergenceWarning", "message": "[IterativeImputer] Early stopping criterion not reached."}] | 153 | 35 |
| C0_NO_WEATHER__FOLD_1 | C0_NO_WEATHER | NO_WEATHER | MVI-B0 | ACADEMIC_INJECTED | FOLD_TRAIN | FOLD_1 | 60000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | dabdbd2d0f8e1251fc2a71b384743ed9ed3132bfed2568e62657b35a3c5c1f27 | 2016-02-09 08:06:39 | 2018-03-26 03:37:17 | NOT_APPLICABLE_INDEPENDENT_MODE | [] | 80 | 26 |
| C1_GUARDED_B0__FOLD_1 | C1_GUARDED_B0 | PRIMARY | MVI-B0 | GUARDED_ORIGINAL | FOLD_TRAIN | FOLD_1 | 60000 | 30000 | FRESH_AUTHORIZED_TRAIN_FIT | dabdbd2d0f8e1251fc2a71b384743ed9ed3132bfed2568e62657b35a3c5c1f27 | 2016-02-09 08:06:39 | 2018-03-26 03:37:17 | NOT_APPLICABLE_MEDIAN_MODE | [] | 153 | 35 |

P0 primary B0 academic; P1 primary A1 academic; C0 independent No-Weather; C1 guarded-original B0 injection sensitivity. C1'in 150.000 full-TRAIN ve ilk fold gerçek fit'i yeni preprocessing öğrenimidir; TASK10/11 deneylerini yeniden çalıştırmak değildir. Validation her dalda aynı gerçek guarded kayıtlardır. Full-TRAIN artefact'ları FOLD_TRAIN factory/load scope'unda reddedilir. All-missing feature politikası explicit failure, unknown categorical OHE block=0 veya TabNet ID=0; constant/zero-IQR fallback TASK11 ile aynı.

## 5. Temporal Cross-validation Design

| fold_id | fit_rows | evaluation_rows | fit_start | fit_end | evaluation_start | evaluation_end | fit_class_counts | evaluation_class_counts | fit_minority_support | evaluation_minority_support | strict_incident_group_overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FOLD_1 | 60000 | 30000 | 2016-02-09 08:06:39 | 2018-03-26 03:37:17 | 2018-03-26 04:23:05 | 2018-12-19 10:44:33 | {'1': 25, '2': 38700, '3': 19245, '4': 2030} | {'1': 5, '2': 19514, '3': 9668, '4': 813} | 25 | 5 | 0 |
| FOLD_2 | 90000 | 30000 | 2016-02-09 08:06:39 | 2018-12-19 10:44:33 | 2018-12-19 10:54:33 | 2019-09-20 09:09:00 | {'1': 30, '2': 58214, '3': 28913, '4': 2843} | {'1': 2, '2': 20736, '3': 8311, '4': 951} | 30 | 2 | 0 |
| FOLD_3 | 120000 | 30000 | 2016-02-09 08:06:39 | 2019-09-20 09:09:00 | 2019-09-20 09:09:13 | 2020-04-30 23:35:07 | {'1': 32, '2': 78950, '3': 37224, '4': 3794} | {'1': 599, '2': 22724, '3': 5855, '4': 822} | 32 | 599 | 0 |

TRAIN içinde Start_Time + raw_row_index sıralaması; ilk yaklaşık %40 ve sonraki üç %20 blok. Boundary timestamp ties tamamen sonraki bloğa gider. Expanding fit; aynı fold'un fit/evaluation üyeleri disjoint. Farklı fold'ların geçmiş evaluation dönemleri sonraki fold'un training geçmişine girebilir; expanding-window tasarımında bu beklenir. Outer 50.000 VALIDATION ve TEST fold'larda yok. Sınıf eşiği performans görülmeden presence>=1, caution<20 olarak sabitlendi. Her iki tarafta dört sınıf mevcut; ikinci evaluation'da sınıf 1 yalnız iki kayıt, sınıf bazlı skorlar ileride yüksek oynaklık taşıyacak. Yeni fuzzy matching yapılmadı; mevcut strict candidate group kesişimleri sıfır, relaxed risk NOT_MEASURED. Reconstruction split'i değiştirilmedi.

## 6. Fold-level Leakage Prevention

Academic fold fit yalnız TASK09 injected TRAIN'in fit üyeliği altkümesinden gelir; orijinal TRAIN ile farklı hücrelerin tam olarak mevcut 124.546 frozen mask key'i olduğu doğrulandı. Fold-mask altkümesi yalnız fit üyelerini kapsar. Fold evaluation orijinal guarded view'dur; evaluation kaydının academic kopyasında bulunan maskeler uygulanmaz. Vocabulary/scaler yalnız o fold'un imputed fit verisinde öğrenilir; diğer fold'dan kategori desteği aktarılmaz. Fit membership checksum, tarih aralığı, kaynak checksum/view, feature order ve fit scope her serialized pipeline JSON'unda bulunur. Transform ve generator schema hazırlığı öncesi/sonrası joblib state hash'leri aynı. [Preprocessing leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

## 7. Representations, Shapes and Sparse Zeros

| pipeline_id | role | representation | shape | dtype | format | density | measured_matrix_buffer_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P0_PRIMARY_B0__FULL_TRAIN | FIT | P1_PERCEPTRON | (150000, 182) | float64 | CSR_SPARSE | 0.127664 | 42422776 |
| P0_PRIMARY_B0__FULL_TRAIN | FIT | P2_LIGHTGBM | (150000, 182) | float64 | CSR_SPARSE | 0.1222 | 40632664 |
| P0_PRIMARY_B0__FULL_TRAIN | FIT | P3_TABNET | (150000, 35) | float64 | DENSE | 0.663854 | 42000000 |
| P0_PRIMARY_B0__FULL_TRAIN | EVALUATION | P1_PERCEPTRON | (50000, 182) | float64 | CSR_SPARSE | 0.127211 | 14091456 |
| P0_PRIMARY_B0__FULL_TRAIN | EVALUATION | P2_LIGHTGBM | (50000, 182) | float64 | CSR_SPARSE | 0.121379 | 13454556 |
| P0_PRIMARY_B0__FULL_TRAIN | EVALUATION | P3_TABNET | (50000, 35) | float64 | DENSE | 0.661498 | 14000000 |
| P1_PRIMARY_A1__FULL_TRAIN | FIT | P1_PERCEPTRON | (150000, 182) | float64 | CSR_SPARSE | 0.127645 | 42416524 |
| P1_PRIMARY_A1__FULL_TRAIN | FIT | P2_LIGHTGBM | (150000, 182) | float64 | CSR_SPARSE | 0.126635 | 42085672 |
| P1_PRIMARY_A1__FULL_TRAIN | FIT | P3_TABNET | (150000, 35) | float64 | DENSE | 0.663754 | 42000000 |
| P1_PRIMARY_A1__FULL_TRAIN | EVALUATION | P1_PERCEPTRON | (50000, 182) | float64 | CSR_SPARSE | 0.127211 | 14091456 |
| P1_PRIMARY_A1__FULL_TRAIN | EVALUATION | P2_LIGHTGBM | (50000, 182) | float64 | CSR_SPARSE | 0.124202 | 13762860 |
| P1_PRIMARY_A1__FULL_TRAIN | EVALUATION | P3_TABNET | (50000, 35) | float64 | DENSE | 0.661498 | 14000000 |
| C0_NO_WEATHER__FULL_TRAIN | FIT | P1_PERCEPTRON | (150000, 81) | float64 | CSR_SPARSE | 0.175739 | 26222776 |
| C0_NO_WEATHER__FULL_TRAIN | FIT | P2_LIGHTGBM | (150000, 81) | float64 | CSR_SPARSE | 0.17574 | 26222884 |
| C0_NO_WEATHER__FULL_TRAIN | FIT | P3_TABNET | (150000, 26) | float64 | DENSE | 0.547495 | 31200000 |
| C0_NO_WEATHER__FULL_TRAIN | EVALUATION | P1_PERCEPTRON | (50000, 81) | float64 | CSR_SPARSE | 0.174722 | 8691504 |
| C0_NO_WEATHER__FULL_TRAIN | EVALUATION | P2_LIGHTGBM | (50000, 81) | float64 | CSR_SPARSE | 0.174722 | 8691516 |
| C0_NO_WEATHER__FULL_TRAIN | EVALUATION | P3_TABNET | (50000, 26) | float64 | DENSE | 0.544327 | 10400000 |
| C1_GUARDED_B0__FULL_TRAIN | FIT | P1_PERCEPTRON | (150000, 182) | float64 | CSR_SPARSE | 0.127664 | 42422776 |
| C1_GUARDED_B0__FULL_TRAIN | FIT | P2_LIGHTGBM | (150000, 182) | float64 | CSR_SPARSE | 0.122212 | 40636612 |
| C1_GUARDED_B0__FULL_TRAIN | FIT | P3_TABNET | (150000, 35) | float64 | DENSE | 0.663854 | 42000000 |
| C1_GUARDED_B0__FULL_TRAIN | EVALUATION | P1_PERCEPTRON | (50000, 182) | float64 | CSR_SPARSE | 0.127211 | 14091456 |
| C1_GUARDED_B0__FULL_TRAIN | EVALUATION | P2_LIGHTGBM | (50000, 182) | float64 | CSR_SPARSE | 0.121379 | 13454556 |
| C1_GUARDED_B0__FULL_TRAIN | EVALUATION | P3_TABNET | (50000, 35) | float64 | DENSE | 0.661498 | 14000000 |
| P0_PRIMARY_B0__FOLD_1 | FIT | P1_PERCEPTRON | (60000, 153) | float64 | CSR_SPARSE | 0.151951 | 16978888 |
| P0_PRIMARY_B0__FOLD_1 | FIT | P2_LIGHTGBM | (60000, 153) | float64 | CSR_SPARSE | 0.151816 | 16964032 |
| P0_PRIMARY_B0__FOLD_1 | FIT | P3_TABNET | (60000, 35) | float64 | DENSE | 0.664241 | 16800000 |
| P0_PRIMARY_B0__FOLD_1 | EVALUATION | P1_PERCEPTRON | (30000, 153) | float64 | CSR_SPARSE | 0.152463 | 8517652 |
| P0_PRIMARY_B0__FOLD_1 | EVALUATION | P2_LIGHTGBM | (30000, 153) | float64 | CSR_SPARSE | 0.152268 | 8506900 |
| P0_PRIMARY_B0__FOLD_1 | EVALUATION | P3_TABNET | (30000, 35) | float64 | DENSE | 0.66648 | 8400000 |
| P0_PRIMARY_B0__FOLD_2 | FIT | P1_PERCEPTRON | (90000, 154) | float64 | CSR_SPARSE | 0.151134 | 25496584 |
| P0_PRIMARY_B0__FOLD_2 | FIT | P2_LIGHTGBM | (90000, 154) | float64 | CSR_SPARSE | 0.150998 | 25474048 |
| P0_PRIMARY_B0__FOLD_2 | FIT | P3_TABNET | (90000, 35) | float64 | DENSE | 0.664989 | 25200000 |
| P0_PRIMARY_B0__FOLD_2 | EVALUATION | P1_PERCEPTRON | (30000, 154) | float64 | CSR_SPARSE | 0.150481 | 8462644 |
| P0_PRIMARY_B0__FOLD_2 | EVALUATION | P2_LIGHTGBM | (30000, 154) | float64 | CSR_SPARSE | 0.1482 | 8336200 |
| P0_PRIMARY_B0__FOLD_2 | EVALUATION | P3_TABNET | (30000, 35) | float64 | DENSE | 0.662114 | 8400000 |
| P0_PRIMARY_B0__FOLD_3 | FIT | P1_PERCEPTRON | (120000, 172) | float64 | CSR_SPARSE | 0.135183 | 33962140 |
| P0_PRIMARY_B0__FOLD_3 | FIT | P2_LIGHTGBM | (120000, 172) | float64 | CSR_SPARSE | 0.12946 | 32544604 |
| P0_PRIMARY_B0__FOLD_3 | FIT | P3_TABNET | (120000, 35) | float64 | DENSE | 0.664328 | 33600000 |
| P0_PRIMARY_B0__FOLD_3 | EVALUATION | P1_PERCEPTRON | (30000, 172) | float64 | CSR_SPARSE | 0.134695 | 8460340 |
| P0_PRIMARY_B0__FOLD_3 | EVALUATION | P2_LIGHTGBM | (30000, 172) | float64 | CSR_SPARSE | 0.128586 | 8082040 |
| P0_PRIMARY_B0__FOLD_3 | EVALUATION | P3_TABNET | (30000, 35) | float64 | DENSE | 0.661931 | 8400000 |
| P1_PRIMARY_A1__FOLD_1 | FIT | P1_PERCEPTRON | (60000, 153) | float64 | CSR_SPARSE | 0.151951 | 16978888 |
| P1_PRIMARY_A1__FOLD_1 | FIT | P2_LIGHTGBM | (60000, 153) | float64 | CSR_SPARSE | 0.150995 | 16873600 |
| P1_PRIMARY_A1__FOLD_1 | FIT | P3_TABNET | (60000, 35) | float64 | DENSE | 0.664241 | 16800000 |
| P1_PRIMARY_A1__FOLD_1 | EVALUATION | P1_PERCEPTRON | (30000, 153) | float64 | CSR_SPARSE | 0.152463 | 8517652 |
| P1_PRIMARY_A1__FOLD_1 | EVALUATION | P2_LIGHTGBM | (30000, 153) | float64 | CSR_SPARSE | 0.151501 | 8464672 |
| P1_PRIMARY_A1__FOLD_1 | EVALUATION | P3_TABNET | (30000, 35) | float64 | DENSE | 0.66648 | 8400000 |
| C0_NO_WEATHER__FOLD_1 | FIT | P1_PERCEPTRON | (60000, 80) | float64 | CSR_SPARSE | 0.178106 | 10498888 |
| C0_NO_WEATHER__FOLD_1 | FIT | P2_LIGHTGBM | (60000, 80) | float64 | CSR_SPARSE | 0.178106 | 10498924 |
| C0_NO_WEATHER__FOLD_1 | FIT | P3_TABNET | (60000, 26) | float64 | DENSE | 0.548017 | 12480000 |
| C0_NO_WEATHER__FOLD_1 | EVALUATION | P1_PERCEPTRON | (30000, 80) | float64 | CSR_SPARSE | 0.179085 | 5277664 |
| C0_NO_WEATHER__FOLD_1 | EVALUATION | P2_LIGHTGBM | (30000, 80) | float64 | CSR_SPARSE | 0.179085 | 5277664 |
| C0_NO_WEATHER__FOLD_1 | EVALUATION | P3_TABNET | (30000, 26) | float64 | DENSE | 0.551032 | 6240000 |
| C1_GUARDED_B0__FOLD_1 | FIT | P1_PERCEPTRON | (60000, 153) | float64 | CSR_SPARSE | 0.151951 | 16978888 |
| C1_GUARDED_B0__FOLD_1 | FIT | P2_LIGHTGBM | (60000, 153) | float64 | CSR_SPARSE | 0.151758 | 16957636 |
| C1_GUARDED_B0__FOLD_1 | FIT | P3_TABNET | (60000, 35) | float64 | DENSE | 0.664241 | 16800000 |
| C1_GUARDED_B0__FOLD_1 | EVALUATION | P1_PERCEPTRON | (30000, 153) | float64 | CSR_SPARSE | 0.152463 | 8517652 |
| C1_GUARDED_B0__FOLD_1 | EVALUATION | P2_LIGHTGBM | (30000, 153) | float64 | CSR_SPARSE | 0.152268 | 8506900 |
| C1_GUARDED_B0__FOLD_1 | EVALUATION | P3_TABNET | (30000, 35) | float64 | DENSE | 0.66648 | 8400000 |

TASK11 gerçek full-TRAIN replay: primary P1/P2=182, P3=35; No-Weather P1/P2=81, P3=26. Fold vocabulary boyutları tablodaki gerçek ölçümlerdir; 182 olması zorlanmaz. P1/P2 CSR, P3 float64 dense; kategorik hücreler integral ID'dir ve cat_idxs/cat_dims kaydedilir. Booleans 0/1, cyclical unscaled, raw timestamps/index/target/audit girdileri model listesine girmez. LightGBM için **zero_as_missing=False**, use_missing=True sözleşmesi açık; gerçek ve sparse implicit zero'lar missing değildir. [LightGBM sparse zero semantics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html). TabNet ID=0 geçerli olsa da known-only TRAIN'de görülmemiş unknown embedding'in öğrenildiği varsayılmaz. Şekiller/density/memory tam gerçek matrislerden ölçüldü; bellek yalnız actual matrix buffers, process toplamı değildir.

## 8. Full-TRAIN Replay and Serialization

Tam TRAIN/VALIDATION üzerinde P0/P1/C0 çıktıları mevcut TASK11 frozen pipeline'ıyla karşılaştırıldı; tüm P1/P2/P3 replay kontrolleri geçti (mutlak tolerans 1e-12). Save/load equivalence ve deterministic exact matrix hash replay her pipeline/representation için evaluation ilk 128 kaydında ayrıca doğrulandı. Replay özetleri pipeline_reproducibility_summary.csv, sütun lineage data/interim/pipeline/feature_lineage.json içindedir. Her learned pipeline ayrı üyelik/scope doğrulanarak yüklenir; yalnız güvenilir local joblib ve uyumlu dependency sürümleri. Büyük full matrix kopyaları kaydedilmedi; doğrulama için yalnız ilk 32 evaluation kayıtlarının representation matrisleri saklandı.

## 9. Synthetic Generation Input Contract

Her gerçek fit dalı için SMOTENC ve CTGAN karma tipli giriş görünümü oluşturulup schema kontrolünden geçirildi; bu real TRAIN view'dur, sentetik veri değildir. SMOTENC numerical TRAIN-fitted scaling, explicit nominal/Boolean categorical indices; CTGAN original-unit numeric ve explicit discrete columns kullanır. Hour/weekday/month ayrık helper'lardır; sin/cos generator girdisi yapılmaz. Severity separate Series'tir; yalnız gelecekteki CTGAN conditional adapter generator için ekleyebilir, modele taşıyamaz. Future output inverse scaling → finite/physical/domain kontrolü → discrete temporal helpers'tan cyclic türetim → frozen real-only representation akışına gider. Augmentation karşılaştırması real-only imputer/encoder/scaler durumunu değiştirmez. Synthetic namespace ayrı string ID; fake raw_row_index veya ölçüm zamanı yasak. Imputed weather ölçülmüş observation diye etiketlenmez. Bu görevde yalnız küçük unit fixture'lar synthetic-contract testinde kullanıldı; **0 sentetik eğitim kaydı** üretildi.

## 10. Experiment Execution Configuration

experiment_execution_schema.json ortak alanları ve altı configuration-only planı içerir: B0 real-only, A1 real-only, No-Weather, guarded-original sensitivity, B0+SMOTENC, B0+CTGAN. Augmentation NONE/SMOTENC/CTGAN; model DUMMY/PERCEPTRON/LIGHTGBM/TABNET seçenekleri sözleşmedir. Tüm kombinasyonlar çalıştırılmadı. Bu görev yeni bir imputation/scaling kazananı seçmedi.

## 11. Validation and Resource Usage

| check | status | category |
| --- | --- | --- |
| WORKING_DATASET_V1 LOCKED and TASK11 ready | PASS | INTEGRATION |
| All permitted prepared source/membership input SHA checks pass | PASS | INTEGRITY |
| Source roles and memberships align, validation disjoint | PASS | INTEGRATION |
| Academic changes equal exactly the existing frozen 124546 mask keys; no new injection | PASS | LEAKAGE |
| FOLD_1 unique/disjoint chronology, class presence, no strict candidate-group overlap | PASS | TEMPORAL_CV |
| FOLD_1 train mask subset excludes fold evaluation members | PASS | LEAKAGE |
| FOLD_2 unique/disjoint chronology, class presence, no strict candidate-group overlap | PASS | TEMPORAL_CV |
| FOLD_2 train mask subset excludes fold evaluation members | PASS | LEAKAGE |
| FOLD_3 unique/disjoint chronology, class presence, no strict candidate-group overlap | PASS | TEMPORAL_CV |
| FOLD_3 train mask subset excludes fold evaluation members | PASS | LEAKAGE |
| 13 behavior fixtures pass, including invalid stage/scope/synthetic cases | PASS | FIXTURE |
| P0_PRIMARY_B0__FULL_TRAIN learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P0_PRIMARY_B0__FULL_TRAIN SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FULL_TRAIN CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FULL_TRAIN FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN FIT P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN FIT P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN FIT P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FULL_TRAIN EVALUATION P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| P0_PRIMARY_B0__FULL_TRAIN transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FULL_TRAIN P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FULL_TRAIN P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FULL_TRAIN P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FULL_TRAIN learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P1_PRIMARY_A1__FULL_TRAIN SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P1_PRIMARY_A1__FULL_TRAIN CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P1_PRIMARY_A1__FULL_TRAIN FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN FIT P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN FIT P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN FIT P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FULL_TRAIN EVALUATION P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| P1_PRIMARY_A1__FULL_TRAIN transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P1_PRIMARY_A1__FULL_TRAIN P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FULL_TRAIN P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FULL_TRAIN P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FULL_TRAIN learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| C0_NO_WEATHER__FULL_TRAIN SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C0_NO_WEATHER__FULL_TRAIN CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C0_NO_WEATHER__FULL_TRAIN FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN FIT P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN FIT P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN FIT P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P1_PERCEPTRON full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P1_PERCEPTRON expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P2_LIGHTGBM full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P2_LIGHTGBM expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FULL_TRAIN EVALUATION P3_TABNET full actual TASK11 replay equivalence | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN P3_TABNET expected full feature count | PASS | REPLAY |
| C0_NO_WEATHER__FULL_TRAIN transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| C0_NO_WEATHER__FULL_TRAIN full No-Weather invariance to weather changes | PASS | LEAKAGE |
| C0_NO_WEATHER__FULL_TRAIN P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FULL_TRAIN P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FULL_TRAIN P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FULL_TRAIN learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| C1_GUARDED_B0__FULL_TRAIN SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C1_GUARDED_B0__FULL_TRAIN CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C1_GUARDED_B0__FULL_TRAIN FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FULL_TRAIN transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| C1_GUARDED_B0__FULL_TRAIN P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FULL_TRAIN P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FULL_TRAIN P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_1 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_1 forbids full-TRAIN components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_1 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_1 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_1 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_1 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_1 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_1 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_1 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_2 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_2 forbids full-TRAIN components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_2 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_2 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_2 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_2 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_2 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_2 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_2 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_3 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_3 forbids full-TRAIN components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_3 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_3 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P0_PRIMARY_B0__FOLD_3 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P0_PRIMARY_B0__FOLD_3 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P0_PRIMARY_B0__FOLD_3 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_3 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P0_PRIMARY_B0__FOLD_3 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FOLD_1 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| P1_PRIMARY_A1__FOLD_1 forbids full-TRAIN components | PASS | LEAKAGE |
| P1_PRIMARY_A1__FOLD_1 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P1_PRIMARY_A1__FOLD_1 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| P1_PRIMARY_A1__FOLD_1 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| P1_PRIMARY_A1__FOLD_1 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| P1_PRIMARY_A1__FOLD_1 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FOLD_1 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| P1_PRIMARY_A1__FOLD_1 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FOLD_1 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| C0_NO_WEATHER__FOLD_1 forbids full-TRAIN components | PASS | LEAKAGE |
| C0_NO_WEATHER__FOLD_1 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C0_NO_WEATHER__FOLD_1 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C0_NO_WEATHER__FOLD_1 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| C0_NO_WEATHER__FOLD_1 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| C0_NO_WEATHER__FOLD_1 full No-Weather invariance to weather changes | PASS | LEAKAGE |
| C0_NO_WEATHER__FOLD_1 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FOLD_1 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| C0_NO_WEATHER__FOLD_1 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FOLD_1 learned components use exact authorized fit rows and no target/audit | PASS | LEAKAGE |
| C1_GUARDED_B0__FOLD_1 forbids full-TRAIN components | PASS | LEAKAGE |
| C1_GUARDED_B0__FOLD_1 SMOTENC training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C1_GUARDED_B0__FOLD_1 CTGAN training-only mixed schema, target separate, no sin/cos | PASS | SYNTHETIC_CONTRACT |
| C1_GUARDED_B0__FOLD_1 FIT P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 FIT P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 FIT P3_TABNET finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 EVALUATION P1_PERCEPTRON finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 EVALUATION P2_LIGHTGBM finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 EVALUATION P3_TABNET finite shape/order | PASS | INTEGRATION |
| C1_GUARDED_B0__FOLD_1 transforms and generator schema construction never refit learned components | PASS | LEAKAGE |
| C1_GUARDED_B0__FOLD_1 P1_PERCEPTRON save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FOLD_1 P2_LIGHTGBM save/load and deterministic replay | PASS | SERIALIZATION |
| C1_GUARDED_B0__FOLD_1 P3_TABNET save/load and deterministic replay | PASS | SERIALIZATION |
| All six planned experiment records include every required schema field | PASS | CONTRACT |
| TASK01-11 reports, configs and source modules remain byte-identical | PASS | INTEGRITY |
| Prior datasets, frozen masks, fitted artifacts and unread TEST/truth stats unchanged | PASS | INTEGRITY |
| Permitted source input SHA checks remain unchanged | PASS | INTEGRITY |
| Four English pipeline/CV/representation/synthetic architecture figures exist | PASS | DELIVERY |
| All serialized pipeline and new artifact checksums verify | PASS | INTEGRITY |

13 davranış fixture'ı: unfitted transform, validation fit, full artifact in fold, target/audit/schema/stage rejection, evaluation injection rejection, unknown, observed preservation/zero-IQR, No-Weather invariance, save/load, synthetic roundtrip/domain rejection, generator validation-data rejection, raw adapter/double guard, invalid config/time. Kaynak kullanımı:

```json
{
  "execution_seconds": 114.627,
  "peak_process_ram_bytes": 794238976,
  "peak_process_ram_mib": 757.45,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
```

Single controller through calculations/figures/checks; sampled just before final small report writes; not method-specific RAM. Per-method peak RAM NOT_MEASURED; controller peak bir yönteme mal edilmez. Fit/setup ve transform/replay süreleri pipeline_resource_usage.csv içindedir; reused TASK11 adımlarında fit yapılmadığı açık işaretlidir.

## 12. Presentation Materials

Dört İngilizce 300 DPI diagram reports/figures/pipeline/ altındadır: End-to-End Preprocessing Pipeline; Temporal Cross-Validation Design; Model-Specific Data Representations; Synthetic Data Integration Architecture. Fit ve transform lane'leri ayrıdır. Altı CSV tablo ve iki dilli sunum notları hazır. Yeni dosyalar/task artefact'ları checksum index ile doğrulanır; önceki grafikler yeniden çizilmedi.

## 13. Limitations and Final Status

**COMPLETE_WITH_WARNINGS — READY_FOR_TASK13**. A1 academic max-iteration uyarısı aynen korundu; gerçek fold A1 sonucu ayrı convergence sütunundadır. Nadir sınıfın çok düşük desteği güvenilir model genelleme sonucu değildir. TEST/truth kapalı, relaxed incident risk ölçülmedi, whole-working 35-feature compliance conditional/PENDING. Smoke testler preprocessing doğruluğunu gösterir, classifier kalitesini göstermez. TASK13 başlatılmadı.
