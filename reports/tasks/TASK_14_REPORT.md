# TASK-14 — CTGAN Synthetic Data Generation

## 1. Executive Summary

TASK-14 CTGAN conditional synthetic data generation tamamlandı (**PARTIAL**). Full-TRAIN için **11,186** sentetik kayıt (Severity 1 = 1,954, Severity 4 = 9,232) üretildi; 150.000 gerçek TRAIN kaydı tamamen korunarak augmented TRAIN = **161,186** oldu. Bağımsız temporal fold çıktıları: FOLD_1 = 4,064, FOLD_2 = 5,689, FOLD_3 = 7,590 (toplam dört ayrı partition'da 28,529 sentetik kayıt). 64 otomatik kontrol ve 6 davranış fixture testi PASS. Bu görevde sınıflandırıcı eğitimi, Optuna, kapsamlı fidelity/utility analizi ve VALIDATION/TEST/truth erişimi yapılmamıştır.

## 2. Environment, Dependencies and Frozen Sources

Mevcut frozen `.venv` ortamındaki çekirdek sürümler değiştirilmeden (`scikit-learn==1.9.1`, `numpy==2.3.3`, `pandas==2.3.3`, `imbalanced-learn==0.14.2`) doğrudan `ctgan==0.13.0`, `rdt==2.1.0` ve CPU-only `torch==2.15.0+cpu` kurulmuş; `pip check` sıfır kırık bağımlılıkla geçmiştir. Sabitlenen ek bağımlılıklar `requirements-task14.txt` dosyasına kaydedilmiştir. Yalnızca TASK-13'teki TRAIN-only scope loader (`load_training_pipeline`) ve frozen `P0_PRIMARY_B0` pipeline'ları kullanılmış; raw CSV, full DuckDB, VALIDATION, TEST ve truth dosyaları açılmamıştır.

## 3. Generator Input, Donor Eligibility and 30,000 Fit Budget

| scope | real_rows | smotenc_eligible_fit_rows | ctgan_eligible_donors | ctgan_actual_fit_rows | fit_cap_policy | fit_sev1 | fit_sev2 | fit_sev3 | fit_sev4 | suspicious_donor_excluded | fit_membership_sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 150000 | 149999 | 149999 | 30000 | 30000 | 631 | 17386 | 7367 | 4616 | 1 | 8519933cd652702b7b8d32fce352b7264bd3a2466b6dd0a85b1ce12ee25a83b3 |
| FOLD_1 | 60000 | 60000 | 60000 | 30000 | 30000 | 25 | 18664 | 9281 | 2030 | 0 | 4818b59d282c1c9613aa9c953e229e7949e99a0d5f271a20cadef808e45d26e2 |
| FOLD_2 | 90000 | 89999 | 89999 | 30000 | 30000 | 30 | 18125 | 9002 | 2843 | 1 | 49a2c795d97c66a221f9d53b5378ee81911b9a545be010c3af8d4c3d8a809e69 |
| FOLD_3 | 120000 | 119999 | 119999 | 30000 | 30000 | 32 | 17787 | 8387 | 3794 | 1 | 641bd6cd436bf98a9993216efc83e45faa7ea78ff5d3f15dc98b249f1cdbf694 |

CTGAN, `P0_PRIMARY_B0` üzerinden orijinal ölçekli (unscaled) 32 karışık tipli öznitelik (9 sayısal, 8 nominal, 12 Boolean, Hour/DayOfWeek/Month) + ayrı koşullu hedef `Severity` = **33 sütun** (24 discrete) ile eğitilmiştir. Altı cyclical sin/cos sütunu, ID, Source, raw_row_index, Start_Time, Weather_Timestamp ve audit sütunları girdi değildir. `raw_row_index=2638812` (703.1 mph) gözlemi TASK-13 ile birebir aynı şekilde yalnız generator donor havuzundan çıkarılmış, gerçek TRAIN içerisinde ve frozen scaler'da korunmuştur. CPU maliyetini sınırlamak için her scope'ta en fazla **30.000** eligible gerçek kayıt örneklenmiştir (tüm eligible Severity 1 ve 4 korunmuş; kalan kapasite Severity 2 ve 3 arasında oransal ve seed=42 ile yerine koymadan dağıtılmıştır). Bu alt örnekleme yalnız CTGAN fit içindir; augmented veri setinde tüm gerçek TRAIN kayıtları korunur ve 30.000 sınırı model performansına göre seçilmemiştir.

## 4. 3-Epoch Feasibility Pilot and CTGAN Configuration

Nihai 50-epoch eğitimlerden önce Full-TRAIN 30.000 fit havuzu üzerinde ayrı bir **3-epoch feasibility pilot** çalıştırıldı (nihai generator olarak kullanılmadı): 3 epoch fit süresi **73.01s** (epoch başı ortalama **24.34s**), peak RAM **698.0 MiB**, nonfinite loss = **0**. Ölçülen pilot süresinden 50-epoch eğitim için hesaplama tahmini **1216.8s (20.28 dk)** olarak hesaplanmış ve 30 dakikalık güvenlik bütçesi içinde olduğu doğrulanmıştır (tahmin gerçekleşmiş süre yerine sunulmamaktadır).

Sabit `SYN-CTGAN-V1` yapılandırması: `embedding_dim=128`, `generator_dim=(128,128)`, `discriminator_dim=(128,128)`, `generator_lr=discriminator_lr=0.0002`, `decay=1e-6`, `batch_size=500` (çift ve `pac=10` ile bölünebilir), `discriminator_steps=1`, `epochs=50`, `log_frequency=True`, `enable_gpu=False` (CPU-only, 4 thread), `seed=42`.

## 5. Full-TRAIN and Fold-Specific Generation & Conditional Rejection Sampling

| scope | Severity | real_count | synthetic_count | augmented_count | real_records_retained |
| --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 631 | 1954 | 2585 | True |
| FULL_TRAIN | 2 | 101674 | 0 | 101674 | True |
| FULL_TRAIN | 3 | 43079 | 0 | 43079 | True |
| FULL_TRAIN | 4 | 4616 | 9232 | 13848 | True |
| FOLD_1 | 1 | 25 | 4 | 29 | True |
| FOLD_1 | 2 | 38700 | 0 | 38700 | True |
| FOLD_1 | 3 | 19245 | 0 | 19245 | True |
| FOLD_1 | 4 | 2030 | 4060 | 6090 | True |
| FOLD_2 | 1 | 30 | 3 | 33 | True |
| FOLD_2 | 2 | 58214 | 0 | 58214 | True |
| FOLD_2 | 3 | 28913 | 0 | 28913 | True |
| FOLD_2 | 4 | 2843 | 5686 | 8529 | True |
| FOLD_3 | 1 | 32 | 2 | 34 | True |
| FOLD_3 | 2 | 78950 | 0 | 78950 | True |
| FOLD_3 | 3 | 37224 | 0 | 37224 | True |
| FOLD_3 | 4 | 3794 | 7588 | 11382 | True |

| target_class | requested_synthetic_rows | generated_candidate_rows | rejected_wrong_class_rows | rejected_invalid_domain_rows | valid_candidates | accepted_final_rows | unused_valid_surplus | acceptance_rate | budget_shortfall | sampling_batches | sampling_seconds | timed_out | scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2524 | 126200 | 122811 | 1435 | 1954 | 1954 | 0 | 0.015483 | 570 | 46 | 11.1012 | False | FULL_TRAIN |
| 4 | 9232 | 106317 | 91368 | 5642 | 9307 | 9232 | 75 | 0.08754 | 0 | 15 | 6.0739 | False | FULL_TRAIN |
| 1 | 100 | 5000 | 4996 | 0 | 4 | 4 | 0 | 0.0008 | 96 | 10 | 1.2995 | False | FOLD_1 |
| 4 | 4060 | 52707 | 48156 | 218 | 4333 | 4060 | 273 | 0.082209 | 0 | 12 | 3.5196 | False | FOLD_1 |
| 1 | 120 | 6000 | 5997 | 0 | 3 | 3 | 0 | 0.0005 | 117 | 12 | 1.6178 | False | FOLD_2 |
| 4 | 5686 | 67979 | 61902 | 161 | 5916 | 5686 | 230 | 0.087027 | 0 | 12 | 4.9091 | False | FOLD_2 |
| 1 | 128 | 6400 | 6397 | 1 | 2 | 2 | 0 | 0.000313 | 126 | 13 | 1.8308 | False | FOLD_3 |
| 4 | 7588 | 145814 | 135965 | 2147 | 7702 | 7588 | 114 | 0.052821 | 0 | 23 | 9.3497 | False | FOLD_3 |

Her scope ve hedef sınıf için bounded conditional rejection sampling (maksimum `50×` aday bütçesi ve 30 dakikalık scope süre sınırı) uygulanmıştır. CTGAN'ın koşullu örnekleme çıktısında gerçek üretilen `Severity` değeri tek tek doğrulanmış, yanlış sınıflı kayıtlar kesinlikle kabul edilmemiş ve etiket üzerine yazılmamıştır (label overwrite yok). Büyük fiziksel ihlaller clipping ile düzeltilmemiş, reddedilmiştir. **Sınırlama:** Rejection sampling, ham CTGAN dağılımından geçersiz ve yanlış sınıflı örnekleri elediği için kabul edilen sentetik dağılımı ham generator dağılımına göre değiştirebilir. Ayrıca FOLD_1/2/3'te Severity 1 için yalnızca 25/30/32 gerçek gözlem bulunduğu ve sentetik üretimin bağımsız gerçek gözlem sayısını artırmadığı sınırlama olarak korunur.

## 6. GAN Training Diagnostics, Validity, Relational Checks and Duplicates

| scope | status | training_status | real_rows | eligible_donors | ctgan_actual_fit_rows | synthetic_rows | augmented_rows | imbalance_ratio_before | imbalance_ratio_after | completed_epochs | nonfinite_losses | total_budget_shortfall | checkpoint_replay_exact | roundoff_corrected_cells | synthetic_real_exact_matches | synthetic_synthetic_repeated_after_first | unique_synthetic_feature_vectors | state_coordinate_outside_observed_train_bounding_box | unseen_train_hour_sunrise_sunset_pairs | outside_real_train_minmax_numeric_cells | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | PARTIAL | TRAINING_COMPLETED | 150000 | 149999 | 30000 | 11186 | 161186 | 161.132 | 39.3323 | 50 | 0 | 570 | True | 0 | 0 | 0 | 11186 | 10043 | 1443 | 332 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_1 | PARTIAL | TRAINING_COMPLETED | 60000 | 60000 | 30000 | 4064 | 64064 | 1548 | 1334.48 | 50 | 0 | 96 | True | 0 | 0 | 0 | 4064 | 3644 | 605 | 113 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_2 | PARTIAL | TRAINING_COMPLETED | 90000 | 89999 | 30000 | 5689 | 95689 | 1940.47 | 1764.06 | 50 | 0 | 117 | True | 0 | 0 | 0 | 5689 | 4735 | 788 | 118 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_3 | PARTIAL | TRAINING_COMPLETED | 120000 | 119999 | 30000 | 7590 | 127590 | 2467.19 | 2322.06 | 50 | 0 | 126 | True | 0 | 0 | 0 | 7590 | 6348 | 972 | 224 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |

| scope | target_class | generated_rows | synthetic_real_exact_match_rows | same_class_real_exact_match_rows | synthetic_synthetic_repeated_after_first | within_class_repeated_after_first | synthetic_duplicate_group_member_rows | unique_feature_vectors | numeric_policy | duplicates_removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 1954 | 0 | 0 | 0 | 0 | 0 | 1954 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FULL_TRAIN | 4 | 9232 | 0 | 0 | 0 | 0 | 0 | 9232 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_1 | 1 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_1 | 4 | 4060 | 0 | 0 | 0 | 0 | 0 | 4060 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_2 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 3 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_2 | 4 | 5686 | 0 | 0 | 0 | 0 | 0 | 5686 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_3 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 2 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_3 | 4 | 7588 | 0 | 0 | 0 | 0 | 0 | 7588 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |

Tüm dört scope'ta 50/50 epoch tamamlanmıştır (`TRAINING_COMPLETED`, nonfinite loss = 0). Generator/discriminator loss eğrilerinin düşmesi tek başına iyi fidelity veya doğrulanmış yakınsama (convergence) kanıtı değildir. Kabul edilen tüm sentetik kayıtlar hard domain validity (sonlu sayısal değerler, eksik yok, fiziksel sınırlar, nominal domainler, 0/1 Boolean, tamsayı Hour/DayOfWeek/Month) ve 6 cyclical sin/cos birim çember kontrollerinden 0 hata ile geçmiştir. Gerçek TRAIN min/max aralığı dışında kalan sayısal CTGAN değerleri hard-invalid sayılmayıp ayrı bir tanı metriği olarak `ctgan_feature_validity.csv` içinde raporlanmıştır. State-koordinat bounding box ve unseen Hour/Sunrise_Sunset çiftleri TASK-13 ile birebir aynı politika ve referans veri üzerinden ölçülmüştür; kapsamlı fidelity/structure değerlendirmesi TASK-15'e bırakılmıştır.

## 7. Frozen Model Representation Integration, Provenance and Reproducibility

| scope | representation | rows | columns | shape | dtype | format | measured_matrix_buffer_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | P1_PERCEPTRON | 11186 | 182 | (11186, 182) | float64 | CSR_SPARSE | 3202392 |
| FULL_TRAIN | P2_LIGHTGBM | 11186 | 182 | (11186, 182) | float64 | CSR_SPARSE | 3202392 |
| FULL_TRAIN | P3_TABNET | 11186 | 35 | (11186, 35) | float64 | DENSE | 3132080 |
| FOLD_1 | P1_PERCEPTRON | 4064 | 153 | (4064, 153) | float64 | CSR_SPARSE | 1152948 |
| FOLD_1 | P2_LIGHTGBM | 4064 | 153 | (4064, 153) | float64 | CSR_SPARSE | 1152948 |
| FOLD_1 | P3_TABNET | 4064 | 35 | (4064, 35) | float64 | DENSE | 1137920 |
| FOLD_2 | P1_PERCEPTRON | 5689 | 154 | (5689, 154) | float64 | CSR_SPARSE | 1601732 |
| FOLD_2 | P2_LIGHTGBM | 5689 | 154 | (5689, 154) | float64 | CSR_SPARSE | 1601732 |
| FOLD_2 | P3_TABNET | 5689 | 35 | (5689, 35) | float64 | DENSE | 1592920 |
| FOLD_3 | P1_PERCEPTRON | 7590 | 172 | (7590, 172) | float64 | CSR_SPARSE | 2150860 |
| FOLD_3 | P2_LIGHTGBM | 7590 | 172 | (7590, 172) | float64 | CSR_SPARSE | 2150860 |
| FOLD_3 | P3_TABNET | 7590 | 35 | (7590, 35) | float64 | DENSE | 2125200 |

Synthetic temporal yardımcılardan 6 cyclical öznitelik yeniden türetilmiş ve mevcut `UnifiedPreprocessor.transform_completed_mixed_type()` API'si üzerinden frozen imputer/encoder/scaler yeniden fit edilmeden dönüştürülmüştür (Full-TRAIN: 182/182/35; Folds: 153/154/172 ve TabNet 35). Her kayıt benzersiz `CTGAN_V1_*` kimliği, generator SHA-256, fit membership SHA-256, source pipeline SHA-256 ve sampling batch kimliği taşır; sahte donor ancestry veya gözlenmiş hava durumu etiketi uydurulmamıştır.

Kaydedilen her CTGAN checkpoint'i diskten yeniden yüklenip aynı seed (42) ve çağrı sırasıyla conditional sampling replay yapılmış ve tüm 4 scope'ta exact digest eşitliği (`max_numeric_diff = 0.0`) doğrulanmıştır. Bağımsız tam retraining determinizmi ek eğitim maliyeti yaratmamak için **NOT_MEASURED** olarak kaydedilmiştir.

## 8. Future TSTR/TRTR Utility Contract (TASK-16)

TASK-13 ve TASK-14 minority-only augmentation setleri dört sınıflı saf TSTR değerlendirmesi için yeterli değildir. `configs/synthetic_utility_budget.json` ile TASK-16 için dört sınıfta eşit **2.000/sınıf (toplam 8.000 synthetic-only)** utility bütçesi sabitlenmiştir. CTGAN mevcut Full-TRAIN fitted generator'ını yeniden kullanabilir; SMOTENC ise sampler final-count semantiğiyle (`eligible_count + 2000`) ayrı üretim gerektirir. TRTR karşılaştırmasında Severity 1 yalnızca 631 gerçek TRAIN kaydına sahip olduğundan replacement ile 2.000 bağımsız gerçek kayıt varmış gibi davranılmayacak; full-real TRTR ve sample-size-controlled TRTR tasarımları TASK-16'da ayrı değerlendirilecektir. Bu görevde utility pool veya classifier üretilmemiştir.

## 9. Validation Checks and Resource Usage

| check | status |
| --- | --- |
| WORKING_DATASET_V1 locked and TASK13 READY_FOR_TASK14 | PASS |
| Augmentation and future TASK16 utility budgets predeclared and valid | PASS |
| CTGAN API compatible and frozen core versions unchanged | PASS |
| Environment pip check passes with zero broken requirements | PASS |
| Six CTGAN fixtures pass (rejection, domain, budget, fit-cap, provenance, isolation) | PASS |
| 3-epoch feasibility pilot completed cleanly with finite losses | PASS |
| FULL_TRAIN completed 50 epochs with zero nonfinite losses | PASS |
| FULL_TRAIN exact fixed synthetic class budgets reached without shortfall | FAIL |
| FULL_TRAIN real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FULL_TRAIN pipeline scope/membership identity correct and no evaluation data read | PASS |
| FULL_TRAIN CTGAN fit membership authorized, <=30k cap, suspicious donor excluded | PASS |
| FULL_TRAIN accepted synthetic output passes all hard validity & unit-circle checks | PASS |
| FULL_TRAIN frozen preprocessing unchanged and representation dimensions match pipeline | PASS |
| FULL_TRAIN saved generator reload verified & replay status documented | PASS |
| FULL_TRAIN full_train_synthetic.parquet checksum verified | PASS |
| FULL_TRAIN full_train_provenance.parquet checksum verified | PASS |
| FULL_TRAIN full_train_ctgan_fit_membership.parquet checksum verified | PASS |
| FULL_TRAIN full_train_ctgan.pkl checksum verified | PASS |
| FULL_TRAIN full_train_loss_history.parquet checksum verified | PASS |
| FULL_TRAIN synthetic IDs unique, separated namespace, actual Severity in {1,4} | PASS |
| FOLD_1 completed 50 epochs with zero nonfinite losses | PASS |
| FOLD_1 exact fixed synthetic class budgets reached without shortfall | FAIL |
| FOLD_1 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_1 pipeline scope/membership identity correct and no evaluation data read | PASS |
| FOLD_1 CTGAN fit membership authorized, <=30k cap, suspicious donor excluded | PASS |
| FOLD_1 accepted synthetic output passes all hard validity & unit-circle checks | PASS |
| FOLD_1 frozen preprocessing unchanged and representation dimensions match pipeline | PASS |
| FOLD_1 saved generator reload verified & replay status documented | PASS |
| FOLD_1 fold_1_synthetic.parquet checksum verified | PASS |
| FOLD_1 fold_1_provenance.parquet checksum verified | PASS |
| FOLD_1 fold_1_ctgan_fit_membership.parquet checksum verified | PASS |
| FOLD_1 fold_1_ctgan.pkl checksum verified | PASS |
| FOLD_1 fold_1_loss_history.parquet checksum verified | PASS |
| FOLD_1 synthetic IDs unique, separated namespace, actual Severity in {1,4} | PASS |
| FOLD_2 completed 50 epochs with zero nonfinite losses | PASS |
| FOLD_2 exact fixed synthetic class budgets reached without shortfall | FAIL |
| FOLD_2 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_2 pipeline scope/membership identity correct and no evaluation data read | PASS |
| FOLD_2 CTGAN fit membership authorized, <=30k cap, suspicious donor excluded | PASS |
| FOLD_2 accepted synthetic output passes all hard validity & unit-circle checks | PASS |
| FOLD_2 frozen preprocessing unchanged and representation dimensions match pipeline | PASS |
| FOLD_2 saved generator reload verified & replay status documented | PASS |
| FOLD_2 fold_2_synthetic.parquet checksum verified | PASS |
| FOLD_2 fold_2_provenance.parquet checksum verified | PASS |
| FOLD_2 fold_2_ctgan_fit_membership.parquet checksum verified | PASS |
| FOLD_2 fold_2_ctgan.pkl checksum verified | PASS |
| FOLD_2 fold_2_loss_history.parquet checksum verified | PASS |
| FOLD_2 synthetic IDs unique, separated namespace, actual Severity in {1,4} | PASS |
| FOLD_3 completed 50 epochs with zero nonfinite losses | PASS |
| FOLD_3 exact fixed synthetic class budgets reached without shortfall | FAIL |
| FOLD_3 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_3 pipeline scope/membership identity correct and no evaluation data read | PASS |
| FOLD_3 CTGAN fit membership authorized, <=30k cap, suspicious donor excluded | PASS |
| FOLD_3 accepted synthetic output passes all hard validity & unit-circle checks | PASS |
| FOLD_3 frozen preprocessing unchanged and representation dimensions match pipeline | PASS |
| FOLD_3 saved generator reload verified & replay status documented | PASS |
| FOLD_3 fold_3_synthetic.parquet checksum verified | PASS |
| FOLD_3 fold_3_provenance.parquet checksum verified | PASS |
| FOLD_3 fold_3_ctgan_fit_membership.parquet checksum verified | PASS |
| FOLD_3 fold_3_ctgan.pkl checksum verified | PASS |
| FOLD_3 fold_3_loss_history.parquet checksum verified | PASS |
| FOLD_3 synthetic IDs unique, separated namespace, actual Severity in {1,4} | PASS |
| All full/fold CTGAN synthetic IDs globally unique and generators distinct per scope | PASS |
| Combined CTGAN provenance row count and checksum verify | PASS |
| Previous TASK01-13 reports, configs, scripts and requirements unchanged | PASS |
| Previous real datasets, masks, pipeline & SMOTENC artifacts and unread validation/test/truth unchanged | PASS |
| All 10 CSV tables and 7 English 300 DPI presentation figures exist and verify | PASS |
| All new CTGAN synthetic, provenance, membership, generator & loss checksums verify | PASS |

| scope | actual_fit_rows | completed_epochs | fit_seconds | mean_epoch_seconds | sampling_seconds | replay_seconds | scope_execution_seconds | peak_scope_process_ram_mib | resource_scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PILOT_3EP_FULL_TRAIN | 30000 | 3 | 73.0088 | 24.3363 | 0.2065 | 0 | 77.6304 | 698.05 | 3-epoch feasibility pilot child process (not used as final generator) |
| FULL_TRAIN | 30000 | 50 | 421.004 | 8.4201 | 17.1751 | 0.4373 | 446.596 | 883.93 | Independent scope child process (fit + rejection sampling + replay + transforms) |
| FOLD_1 | 30000 | 50 | 351.819 | 7.0364 | 4.8191 | 0.452 | 360.072 | 631.14 | Independent scope child process (fit + rejection sampling + replay + transforms) |
| FOLD_2 | 30000 | 50 | 409.444 | 8.1889 | 6.5269 | 0.6396 | 420.971 | 706.62 | Independent scope child process (fit + rejection sampling + replay + transforms) |
| FOLD_3 | 30000 | 50 | 380.236 | 7.6047 | 11.1805 | 0.6627 | 397.531 | 794.85 | Independent scope child process (fit + rejection sampling + replay + transforms) |

Controller resource snapshot:

```json
{
  "execution_seconds": 1662.287,
  "peak_process_ram_bytes": 622788608,
  "peak_process_ram_mib": 593.94,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
```


## 10. Final Status and Limitations

**PARTIAL** (`ready_for_task15=False`). Sınırlamalar: (1) 30.000 satırlık CPU fit sınırı ve rejection sampling kabul edilen dağılımı değiştirebilir; (2) Fold Severity 1 gerçek desteği 25/30/32 ile sınırlıdır; (3) Loss eğrileri tek başına fidelity/convergence kanıtı değildir; (4) Bağımsız CTGAN retraining determinizmi NOT_MEASURED; (5) Kapsamlı fidelity/structure TASK-15'e, utility/classifier değerlendirmesi TASK-16+ aşamalarına bırakılmıştır. TASK-14 tamamlanmıştır; TASK-15 başlatılmamıştır.
