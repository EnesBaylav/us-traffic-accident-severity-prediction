# TASK-25 Presentation Blueprint (50 Slides — Handoff Specification)

> **Scope Note:** No PowerPoint (`.pptx`) file was generated in TASK-24. Presentation duration is not assumed. All 50 slides below map directly to verified TASK-01–24 artifacts. For Slide 8 (`Python describe()`), TASK-25 should render a clean visual table image from verified CSV statistics and never mislabel plain text as an interactive screenshot.

### Slide 01 — Title & Project Scope
- **Main Message:** End-to-end imbalanced tabular ML study on US Accidents traffic-impact severity.
- **Verified Numerical Claims:** 250k sampled from 7.73M raw; 3 model families; 2 synthetic methods
- **Required Table/Figure Asset:** `None (Title Slide)`
- **Source Task:** `TASK-01, TASK-24`
- **Turkish Presenter Notes:** Proje başlığını, ekip rollerini ve hedefin trafik akışı etkisi olduğunu vurgula.
- **Potential Oral Defense Question:** See `Q01` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 02 — Business Domain & Motivation
- **Main Message:** Predicting traffic-flow impact (Severity 1-4) of already-occurred incidents.
- **Verified Numerical Claims:** NOT accident occurrence, injury, or mortality prediction
- **Required Table/Figure Asset:** `None (Domain Diagram)`
- **Source Task:** `TASK-01, TASK-24`
- **Turkish Presenter Notes:** Trafik yönetimi ve geriye dönük analiz odağını netleştir.
- **Potential Oral Defense Question:** See `Q01` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 03 — Scope & Hard Project Constraints
- **Main Message:** Strict adherence to instructor bounds and leakage-free governance.
- **Verified Numerical Claims:** >=20k rows (250k), >=20 features (35), >=30% non-numeric, 4 classes, 6 plots
- **Required Table/Figure Asset:** `reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv`
- **Source Task:** `TASK-24`
- **Turkish Presenter Notes:** Hocanın zorunlu kısıtlarına uyum ve %5 eksik veri koşulunu özetle.
- **Potential Oral Defense Question:** See `Q10` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 04 — Dataset Provenance & Authenticity
- **Main Message:** Real-world streaming traffic API data (Moosavi et al.), NOT manually entered.
- **Verified Numerical Claims:** 7,728,394 raw rows x 46 cols (2.85 GiB); 2016-01 to 2023-03
- **Required Table/Figure Asset:** `configs/working_dataset_manifest.json`
- **Source Task:** `TASK-01, TASK-02`
- **Turkish Presenter Notes:** Verinin gerçek trafik API akışlarından toplandığını açıkla.
- **Potential Oral Defense Question:** See `Q02` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 05 — Dataset Preview: Real-World Accident Samples
- **Main Message:** Representative anonymized accident records showing mixed types.
- **Verified Numerical Claims:** Real samples from TRAIN (no IDs/streets/exact coords in slide)
- **Required Table/Figure Asset:** `reports/tables/presentation_real_samples.csv (or TASK-02 samples)`
- **Source Task:** `TASK-02`
- **Turkish Presenter Notes:** Sayısal, kategorik ve boolean karışımını gerçek örneklerle göster.
- **Potential Oral Defense Question:** See `Q07` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 06 — Attribute Dictionary & Target Semantics
- **Main Message:** 29 leak-free base attributes + 6 engineered cyclical features = 35.
- **Verified Numerical Claims:** 17 raw columns excluded (End_Time, Distance, Description, ID, Source)
- **Required Table/Figure Asset:** `configs/feature_policy.json`
- **Source Task:** `TASK-04`
- **Turkish Presenter Notes:** Neden 17 sütunun sızıntı veya kimlik olarak çıkarıldığını anlat.
- **Potential Oral Defense Question:** See `Q07` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 07 — Variable-Value Summary Table
- **Main Message:** Cardinality, data types, and observed ranges across all base features.
- **Verified Numerical Claims:** 9 numeric, 8 nominal (State=49, Weather=70), 12 Boolean
- **Required Table/Figure Asset:** `configs/model_representation_manifest.json`
- **Source Task:** `TASK-02, TASK-11`
- **Turkish Presenter Notes:** Kategorik kardinalite ve veri tiplerini tablo üzerinden özetle.
- **Potential Oral Defense Question:** See `Q13` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 08 — Python describe() Output & Statistical Profile
- **Main Message:** Summary statistics of numerical predictors (central tendency & spread).
- **Verified Numerical Claims:** NOTE FOR TASK-25: Capture clean rendered Python describe() image from verified CSV; do NOT label raw text as screenshot.
- **Required Table/Figure Asset:** `reports/tables/train_iqr_summary.csv`
- **Source Task:** `TASK-02, TASK-07`
- **Turkish Presenter Notes:** TASK-25'te doğrulanmış CSV'den temiz Python describe() görseli üretilecek.
- **Potential Oral Defense Question:** See `Q04` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 09 — Data Quality Audit: Duplicates, Validity & Variance
- **Main Message:** Systematic structural validation without arbitrary row deletion.
- **Verified Numerical Claims:** 0 confirmed duplicates deleted; 703.1 mph Wind_Speed flagged; Country constant
- **Required Table/Figure Asset:** `data/interim/prepared/validity_audit_flags.parquet`
- **Source Task:** `TASK-05, TASK-07`
- **Turkish Presenter Notes:** Potansiyel tekrarlar ile kesin kopya ayrımını vurgula.
- **Potential Oral Defense Question:** See `Q08` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 10 — Data Distributions: Skewness & Class Imbalance
- **Main Message:** Extreme class imbalance (1:161 in TRAIN) and skewed weather distributions.
- **Verified Numerical Claims:** TRAIN: Sev1=631, Sev2=101,671, Sev3=43,082, Sev4=4,616
- **Required Table/Figure Asset:** `reports/figures/eda/numerical_histograms_central.png`
- **Source Task:** `TASK-03`
- **Turkish Presenter Notes:** Sınıf dengesizliğinin neden Accuracy'yi anlamsız kıldığını açıkla.
- **Potential Oral Defense Question:** See `Q26` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 11 — Outliers & IQR Analysis (Instructor Question)
- **Main Message:** Exact IQR = Q3-Q1, 1.5*IQR fences, and zero-IQR edge cases.
- **Verified Numerical Claims:** Visibility & Precipitation have IQR=0; 47,575 IQR-flagged cells in dev
- **Required Table/Figure Asset:** `reports/tables/train_iqr_summary.csv`
- **Source Task:** `TASK-07`
- **Turkish Presenter Notes:** Hocanın 'IQR değeriniz kaç?' sorusuna tam tablo ile cevap ver.
- **Potential Oral Defense Question:** See `Q05` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 12 — Why We Did Not Delete Outliers
- **Main Message:** Preserving valid extreme weather/traffic events protects minority Severity 4.
- **Verified Numerical Claims:** 703.1 mph Wind_Speed kept in real TRAIN, excluded from synthetic donors only
- **Required Table/Figure Asset:** `reports/tables/train_iqr_summary.csv`
- **Source Task:** `TASK-07, TASK-13`
- **Turkish Presenter Notes:** Aykırı değerleri silmemenin bilimsel gerekçesini net anlat.
- **Potential Oral Defense Question:** See `Q04` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 13 — Temporal Split vs. Random Split
- **Main Message:** Strict chronological partitioning prevents future leakage.
- **Verified Numerical Claims:** TRAIN 2016-2020 (150k), VAL 2020-2021 (50k), TEST 2022-2023 (50k); 0 overlap
- **Required Table/Figure Asset:** `configs/working_dataset_manifest.json`
- **Source Task:** `TASK-06`
- **Turkish Presenter Notes:** Neden zamana göre böldüğümüzü ve 3 genişleyen CV fold'unu açıkla.
- **Potential Oral Defense Question:** See `Q03` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 14 — Timestamp-Guarded Weather Leakage Prevention
- **Main Message:** Masking weather recorded AFTER Start_Time or with unknown timestamps.
- **Verified Numerical Claims:** TRAIN masked=566,379 cells; VAL=217,679; TEST=217,499
- **Required Table/Figure Asset:** `configs/guarded_dataset_manifest.json`
- **Source Task:** `TASK-07`
- **Turkish Presenter Notes:** Kaza sonrası hava verisinin nasıl sızıntı yaratacağını göster.
- **Potential Oral Defense Question:** See `Q06` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 15 — Missing Value Analysis & Academic 5% Bound
- **Main Message:** Natural, timestamp-masked, and 124,546 systematically injected NaNs.
- **Verified Numerical Claims:** 29-base: 362,500/7.25M = 5.00% (PASS); 35-eng: 4.14% (CONDITIONAL)
- **Required Table/Figure Asset:** `configs/academic_missingness_manifest.json`
- **Source Task:** `TASK-08`
- **Turkish Presenter Notes:** 29 vs 35 özellik payda farkını dürüstçe açıkla.
- **Potential Oral Defense Question:** See `Q10` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 16 — Mandatory Plot 1: Missingness Heatmap & Dendrogram
- **Main Message:** Co-missingness structure across weather and twilight features.
- **Verified Numerical Claims:** Weather variables cluster tightly under timestamp guard
- **Required Table/Figure Asset:** `reports/figures/missingness/guarded_missingness_correlation_heatmap.png; missingness_dendrogram.png`
- **Source Task:** `TASK-08`
- **Turkish Presenter Notes:** Zorunlu 1. grafik: Eksiklik korelasyon haritası ve dendrogram.
- **Potential Oral Defense Question:** See `Q10` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 17 — Imputation Strategy: B0 vs. A1 (MICE)
- **Main Message:** Median/Mode baseline (B0) vs. IterativeImputer BayesianRidge (A1).
- **Verified Numerical Claims:** Evaluated across R1 MCAR, R2 MAR, and R3 Weather-block holdouts
- **Required Table/Figure Asset:** `reports/tasks/TASK_10_REPORT.md`
- **Source Task:** `TASK-09, TASK-10`
- **Turkish Presenter Notes:** Basit medyan/mod ile ileri MICE yaklaşımını karşılaştır.
- **Potential Oral Defense Question:** See `Q11` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 18 — Imputation: What We Learned
- **Main Message:** Better numerical reconstruction does not guarantee better classification.
- **Verified Numerical Claims:** A1 had max_iter=10 convergence warnings; B0 remained competitive downstream
- **Required Table/Figure Asset:** `reports/tasks/TASK_10_REPORT.md`
- **Source Task:** `TASK-10`
- **Turkish Presenter Notes:** İleri MVI'nın neden her zaman sınıflandırmayı sıçratmadığını açıkla.
- **Potential Oral Defense Question:** See `Q11` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 19 — Feature Engineering: Encoding & Cyclical Time
- **Main Message:** Model-specific representations from 29 base + 6 cyclical features.
- **Verified Numerical Claims:** OHE 182 CSR (Perceptron/LightGBM) vs. 35 native IDs (TabNet)
- **Required Table/Figure Asset:** `configs/model_representation_manifest.json`
- **Source Task:** `TASK-11`
- **Turkish Presenter Notes:** Sin/Cos döngüsel zaman ve model bazlı kodlama ayrımını göster.
- **Potential Oral Defense Question:** See `Q12` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 20 — Scaling & Zero-IQR Fallback (Before/After)
- **Main Message:** RobustScaler with automatic StandardScaler fallback on zero-IQR columns.
- **Verified Numerical Claims:** LightGBM uses unscaled numeric values; Perceptron & TabNet use ROBUST_FALLBACK
- **Required Table/Figure Asset:** `configs/preprocessing_pipeline_manifest.json`
- **Source Task:** `TASK-11, TASK-12`
- **Turkish Presenter Notes:** Scaling öncesi/sonrası farkını ve sıfır-IQR önlemini açıkla.
- **Potential Oral Defense Question:** See `Q05` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 21 — End-to-End Leak-Free Preprocessing Pipeline
- **Main Message:** UnifiedPreprocessor enforces fit-on-TRAIN-only and fold isolation.
- **Verified Numerical Claims:** P0_PRIMARY_B0 (182/35), C0_NO_WEATHER (81/26), 3 fold-local pipelines
- **Required Table/Figure Asset:** `reports/figures/pipeline/end_to_end_preprocessing_pipeline.png`
- **Source Task:** `TASK-12`
- **Turkish Presenter Notes:** Veri sızıntısını kod düzeyinde engelleyen pipeline mimarisini anlat.
- **Potential Oral Defense Question:** See `Q41` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 22 — Synthetic Data Generation: SMOTENC vs. CTGAN
- **Main Message:** Two distinct mixed-type generators on identical eligible donor pools.
- **Verified Numerical Claims:** 11,756 full-TRAIN synthetic (2,524 Sev1 + 9,232 Sev4 -> 161,756); fold-local budgets
- **Required Table/Figure Asset:** `configs/synthetic_augmentation_budget.json`
- **Source Task:** `TASK-13, TASK-14`
- **Turkish Presenter Notes:** SMOTENC (k-NN) ile CTGAN (derin GAN) yöntem farkını özetle.
- **Potential Oral Defense Question:** See `Q14` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 23 — CTGAN Training & TASK-14A Checkpoint Recovery
- **Main Message:** Honest reporting of TASK-14 909-row Sev1 shortfall and recovery.
- **Verified Numerical Claims:** 50 epochs, 30k CPU fit cap; TASK-14A recovered 909 valid rows (seed=43, NO retraining)
- **Required Table/Figure Asset:** `configs/ctgan_sampling_recovery_manifest.json`
- **Source Task:** `TASK-14, TASK-14A`
- **Turkish Presenter Notes:** TASK-14 PARTIAL durumunu gizlemeden TASK-14A kurtarmasını anlat.
- **Potential Oral Defense Question:** See `Q15` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 24 — Mandatory Plot 2: Synthetic Fidelity (KDE/Hist)
- **Main Message:** SMOTENC closely tracks real marginals; CTGAN shows mode smoothing.
- **Verified Numerical Claims:** KS: SMOTENC 0.0289 vs CTGAN 0.5142; Norm-W: 0.0414 vs 0.2598
- **Required Table/Figure Asset:** `reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png`
- **Source Task:** `TASK-15`
- **Turkish Presenter Notes:** Zorunlu 2. grafik: Gerçek vs. sentetik dağılım karşılaştırması.
- **Potential Oral Defense Question:** See `Q14` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 25 — Mandatory Plot 3: Synthetic Structure (Corr Delta)
- **Main Message:** Absolute Correlation Difference Matrix |Corr_Real - Corr_Synthetic|.
- **Verified Numerical Claims:** Mean |CorrDelta|: SMOTENC 0.0268 vs CTGAN 0.0932; TVD: 0.0421 vs 0.1005
- **Required Table/Figure Asset:** `reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png`
- **Source Task:** `TASK-15`
- **Turkish Presenter Notes:** Zorunlu 3. grafik: Korelasyon fark matrisi ısı haritası.
- **Potential Oral Defense Question:** See `Q14` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 26 — Synthetic Data: Utility (TRTR, TSTR & ROS)
- **Main Message:** Fixed LightGBM utility across 8,000-row 4-class pools and augmentation.
- **Verified Numerical Claims:** VAL Macro F1: Real 0.3048, +SMOTENC 0.3128, +ROS 0.3103, +CTGAN 0.3012
- **Required Table/Figure Asset:** `configs/synthetic_utility_results_manifest.json`
- **Source Task:** `TASK-16`
- **Turkish Presenter Notes:** Yüksek istatistiksel sadakatin otomatik utility garantilemediğini vurgula.
- **Potential Oral Defense Question:** See `Q17` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 27 — Model 1: Perceptron Baseline & Epoch Tuning
- **Main Message:** Incremental OvR partial_fit over 12 configs x 5 epoch checkpoints.
- **Verified Numerical Claims:** Selected ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs; CV winner P17-06_ROS (0.2953)
- **Required Table/Figure Asset:** `configs/perceptron_experiment_manifest.json`
- **Source Task:** `TASK-17`
- **Turkish Presenter Notes:** Perceptron'un epoch bazlı öğrenme eğrisi ve seçim sürecini anlat.
- **Potential Oral Defense Question:** See `Q21` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 28 — Model 2: LightGBM & 30-Trial Optuna TPE
- **Main Message:** Sequential Optuna optimization on 3 expanding temporal folds.
- **Verified Numerical Claims:** Trial #15: n_estimators=400 (1,600 trees), lr=0.1606, depth=6, leaves=28; CV=0.3668
- **Required Table/Figure Asset:** `reports/figures/lightgbm/02_optuna_optimization_history.png`
- **Source Task:** `TASK-18`
- **Turkish Presenter Notes:** 30 denemeli Optuna optimizasyonunu ve 400 iterasyon = 1,600 ağaç detayını anlat.
- **Potential Oral Defense Question:** See `Q22` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 29 — Model 3: TabNet Architecture & Training
- **Main Message:** Controlled Compact vs. Medium comparison with sparsemax masks.
- **Verified Numerical Claims:** T19-B_MEDIUM (n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 full-TRAIN params)
- **Required Table/Figure Asset:** `reports/tables/tabnet_architecture_comparison.csv`
- **Source Task:** `TASK-19`
- **Turkish Presenter Notes:** TabNet mimari seçimini ve weights=0 + CrossEntropyLoss tasarımını anlat.
- **Potential Oral Defense Question:** See `Q24` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 30 — Training Summary: Epochs, Settings & Runtime
- **Main Message:** Side-by-side comparison of winning hyperparameters and training budgets.
- **Verified Numerical Claims:** Perceptron 20 ep; LightGBM 400 iter; TabNet 15 ep (CPU <=4 threads)
- **Required Table/Figure Asset:** `reports/final/FINAL_RESOURCE_USAGE.csv`
- **Source Task:** `TASK-17–19`
- **Turkish Presenter Notes:** Her modelin ne kadar eğitildiğini ve hangi ayarın kazandığını özetle.
- **Potential Oral Defense Question:** See `Q23` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 31 — Handling Class Imbalance & Decision Policies
- **Main Message:** Comparing weighting, ROS, SMOTENC, CTGAN, and 540 OOF multiplier policies.
- **Verified Numerical Claims:** 15/540 policies passed FPR<=0.01 guardrail; all CV winners kept P_IDENTITY
- **Required Table/Figure Asset:** `configs/imbalance_decision_policy_manifest.json`
- **Source Task:** `TASK-20`
- **Turkish Presenter Notes:** Dengesiz veri stratejilerinin zayıf ve güçlü modellerdeki farklı etkisini anlat.
- **Potential Oral Defense Question:** See `Q25` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 32 — Final Locked TEST Protocol & 10 Candidates
- **Main Message:** Single frozen evaluation protocol on 50,000 unseen 2022-2023 records.
- **Verified Numerical Claims:** Predictions SHA-256 locked BEFORE reading TEST labels; 0 TEST tuning
- **Required Table/Figure Asset:** `configs/final_test_evaluation_manifest.json`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** TEST izolasyonunu ve 10 kilitli adayın rol ayrımını açıkla.
- **Potential Oral Defense Question:** See `Q30` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 33 — Final TEST Results: All 10 Candidates
- **Main Message:** Primary winner vs. Best Observed vs. Real-Only vs. Majority Dummy.
- **Verified Numerical Claims:** Primary: LGBM 0.2688 > TabNet 0.2565 > Perc 0.1764; Best Obs: LGBM ROS 0.2789; No-Weather 0.2732
- **Required Table/Figure Asset:** `reports/figures/final_test/04_all_registered_candidates_macro_f1.png`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Birincil kazanan ile en yüksek gözlenen aday ayrımını net sun.
- **Potential Oral Defense Question:** See `Q28` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 34 — Mandatory Plot 5a: Combined Multiclass OvR ROC
- **Main Message:** LightGBM leads clearly on Severity 3 (0.719) & 4 (0.738); TabNet in between.
- **Verified Numerical Claims:** Macro ROC-AUC: LGBM 0.6189, TabNet 0.5871, Perc 0.5035; Sev1 <0.50
- **Required Table/Figure Asset:** `reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Zorunlu 5a grafiği: Çok-sınıflı OvR ROC eğrileri.
- **Potential Oral Defense Question:** See `Q28` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 35 — Mandatory Plot 5b: Combined Precision-Recall
- **Main Message:** AP and trapezoidal PR-AUC reported separately; Dummy 0.625 explained.
- **Verified Numerical Claims:** Macro AP: LGBM 0.2766, TabNet 0.2643, Perc 0.2472, Dummy 0.2500
- **Required Table/Figure Asset:** `reports/figures/final_test/07_combined_precision_recall_curves.png`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Zorunlu 5b grafiği: PR eğrileri ve Dummy 0.625 artefakt uyarısı.
- **Potential Oral Defense Question:** See `Q27` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 36 — Mandatory Plot 6: 3-Model Confusion Matrix Grid
- **Main Message:** Row-normalized confusion matrices on shared 0-1 color scale.
- **Verified Numerical Claims:** 83-90% of Sev1 collapses into Sev2; LGBM recalls 28.2% of Sev4 & 52% of Sev3
- **Required Table/Figure Asset:** `reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Zorunlu 6. grafik: Üç modelin yan yana normalize karmaşıklık matrisi.
- **Potential Oral Defense Question:** See `Q26` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 37 — Paired Bootstrap Uncertainty Intervals
- **Main Message:** Row-stratified and calendar-week block bootstraps (1,000 replicates).
- **Verified Numerical Claims:** LGBM > TabNet > Perc strictly >0; TabNet SMOTENC +0.0216 & LGBM ROS +0.0098 >0
- **Required Table/Figure Asset:** `reports/figures/final_test/12_paired_macro_f1_difference_intervals.png`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Takvim-haftası blok bootstrap'ın zamansal bağımlılığı nasıl koruduğunu açıkla.
- **Potential Oral Defense Question:** See `Q29` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 38 — Temporal Generalization: CV -> VAL -> TEST
- **Main Message:** Consistent performance decay under chronological shift.
- **Verified Numerical Claims:** LGBM: CV 0.3800 -> VAL 0.3107 -> TEST 0.2688; TabNet: 0.3254 -> 0.2864 -> 0.2565
- **Required Table/Figure Asset:** `reports/tables/final_test_temporal_generalization.csv`
- **Source Task:** `TASK-21`
- **Turkish Presenter Notes:** Zaman ilerledikçe performans düşüşünü şeffaf biçimde göster.
- **Potential Oral Defense Question:** See `Q03` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 39 — Error Analysis: Misclassification Taxonomy
- **Main Message:** Dominant errors are 2->3/4 spillover and minority 1/3/4 -> 2 collapse.
- **Verified Numerical Claims:** Primary LGBM top pairs: 2->3 (11,125), 2->4 (3,203), 1->2 (850)
- **Required Table/Figure Asset:** `reports/figures/error_analysis/01_top_misclassification_pairs.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** En sık hata çiftlerini ve yanlış alarm (FP) maliyetini anlat.
- **Potential Oral Defense Question:** See `Q35` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 40 — Temporal Label Shift & Absent 2023 Classes
- **Main Message:** Severe class prior shift from TRAIN to TEST and zero Sev1/3 in 2023.
- **Verified Numerical Claims:** Label TVD=0.2537; Sev2 67.8%->91.7%; 2023-01..03 absent Sev1 & Sev3
- **Required Table/Figure Asset:** `reports/figures/error_analysis/02_temporal_class_distribution_shift.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** 2023 aylarında Severity 1 ve 3'ün tamamen yok olduğunu göster.
- **Potential Oral Defense Question:** See `Q31` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 41 — Source Mix Shift & Diagnostic Error Rates
- **Main Message:** Source1 rose from 27.5% (TRAIN) to 88.1% (TEST) — metadata only.
- **Verified Numerical Claims:** Plausible explanation for drift, NOT proven causal label policy change
- **Required Table/Figure Asset:** `reports/figures/error_analysis/05_source_specific_error_analysis.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** Source kayması ile nedensellik sınırını dikkatle ayır.
- **Potential Oral Defense Question:** See `Q32` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 42 — Severity 1 Ranking Collapse (VAL -> TEST)
- **Main Message:** Score distribution shift proves ranking failure, not just thresholding.
- **Verified Numerical Claims:** Sev1 ROC-AUC: LGBM 0.708->0.433; TabNet 0.769->0.495
- **Required Table/Figure Asset:** `reports/figures/error_analysis/11_severity1_score_distribution_shift.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** Eşik ayarının tek başına neden Severity 1'i kurtaramadığını göster.
- **Potential Oral Defense Question:** See `Q31` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 43 — Three-Model Agreement & Shared Failures
- **Main Message:** 18.3% of TEST records are missed by ALL three primary models.
- **Verified Numerical Claims:** All-3-wrong=9,162 (Sev1 98.4%, Sev4 50.6%); All-3-right=13,627 (27.3%)
- **Required Table/Figure Asset:** `reports/figures/error_analysis/12_model_agreement_and_shared_errors.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** Hataların tekil model değil ortak veri/kayma sorunu olduğunu vurgula.
- **Potential Oral Defense Question:** See `Q35` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 44 — Weather Missingness & No-Weather Control
- **Main Message:** Error rates by timestamp availability and paired Weather vs No-Weather.
- **Verified Numerical Claims:** No-Weather LGBM (0.2732) vs Real B0 (0.2691): delta=+0.0040 (CI straddles 0)
- **Required Table/Figure Asset:** `reports/figures/error_analysis/07_weather_missingness_and_classification_errors.png`
- **Source Task:** `TASK-22`
- **Turkish Presenter Notes:** Hava verisinin kısıtlı artımlı katkısını kontrollü kıyaslamayla anlat.
- **Potential Oral Defense Question:** See `Q33` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 45 — Mandatory Plot 4: What the Models Look At (GBDT vs TabNet)
- **Main Message:** LightGBM spreads gain broadly; TabNet selects ~3 sparse features/step.
- **Verified Numerical Claims:** LGBM Geo gain=46.45% (Lng 16.4%, Lat 15.2%, State 13.4%, TZ 1.4%); TabNet sparsity ~91%
- **Required Table/Figure Asset:** `reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png`
- **Source Task:** `TASK-23`
- **Turkish Presenter Notes:** Zorunlu 4. grafik: LightGBM vs TabNet adım-bazlı maske karşılaştırması.
- **Potential Oral Defense Question:** See `Q36` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 46 — Common Grouped & Bundle Permutation Importance
- **Main Message:** Shared VALIDATION (n=10,000, 3x) performance-based ranking.
- **Verified Numerical Claims:** Geography drop: LGBM +0.0610, TabNet +0.0276, Perc +0.0280; Weather <= +0.0093
- **Required Table/Figure Asset:** `reports/figures/explainability/08_feature_bundle_importance.png`
- **Source Task:** `TASK-23`
- **Turkish Presenter Notes:** Coğrafya paketinin açık ara baskınlığını ortak metrikle göster.
- **Potential Oral Defense Question:** See `Q44` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 47 — Native LightGBM TreeSHAP (Raw Margin Additivity)
- **Main Message:** Class-specific signed-first SHAP on VALIDATION (n=512).
- **Verified Numerical Claims:** Additivity max_dev <= 3.20e-14; Sev1 top: Month & Start_Lat; Sev4 top: State & Hour
- **Required Table/Figure Asset:** `reports/figures/explainability/09_class_specific_shap_summary.png`
- **Source Task:** `TASK-23`
- **Turkish Presenter Notes:** SHAP'ın ham log-odds marjı olduğunu ve nedensellik olmadığını belirt.
- **Potential Oral Defense Question:** See `Q37` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 48 — Verified Errata & Methodological Transparency
- **Main Message:** Open audit of minor reporting discrepancies across 23 tasks.
- **Verified Numerical Claims:** TASK-21 Dummy PR-AUC=0.625, REF_P17 Sev1=0.0127; TASK-22 Peak RAM=NOT_MEASURED
- **Required Table/Figure Asset:** `reports/final/VERIFIED_ERRATA.md`
- **Source Task:** `TASK-24`
- **Turkish Presenter Notes:** Bilimsel şeffaflık ve değiştirilemez denetim izi yaklaşımını özetle.
- **Potential Oral Defense Question:** See `Q43` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 49 — Business Conclusions & Deployment Readiness
- **Main Message:** Retrospective traffic-impact research ONLY — NOT ready for deployment.
- **Verified Numerical Claims:** NOT_READY_FOR_OPERATIONAL_DEPLOYMENT; uncalibrated scores & drift
- **Required Table/Figure Asset:** `reports/final/FINAL_ACADEMIC_REPORT_EN.md`
- **Source Task:** `TASK-24`
- **Turkish Presenter Notes:** İş sonuçlarını, sınırları ve neden canlı dağıtım yapılmaması gerektiğini özetle.
- **Potential Oral Defense Question:** See `Q40` in `ORAL_DEFENSE_QA_EN_TR.md`

### Slide 50 — Conclusion, Future Work & Live Code Defense Handoff
- **Main Message:** Summary of scientific takeaways and transition to Students 2 & 3 code walk.
- **Verified Numerical Claims:** Future: domain adaptation, calibration split, road volume features
- **Required Table/Figure Asset:** `reports/final/REPRODUCIBILITY_GUIDE.md`
- **Source Task:** `TASK-24`
- **Turkish Presenter Notes:** Kapanış ve canlı kod savunması için Öğrenci 2 ve 3'e devir.
- **Potential Oral Defense Question:** See `Q45` in `ORAL_DEFENSE_QA_EN_TR.md`
