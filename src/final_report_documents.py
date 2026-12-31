"""Generate FINAL_ACADEMIC_REPORT_EN.md, FINAL_ACADEMIC_REPORT_EN.docx, FINAL_EXECUTIVE_SUMMARY_TR.md,
VERIFIED_ERRATA.md, REPRODUCIBILITY_GUIDE.md, ORAL_DEFENSE_QA_EN_TR.md, and TASK25_PRESENTATION_BLUEPRINT.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_TITLE = (
    "US Traffic Accident Severity Prediction: A Comparative Study of Missing Value Imputation, "
    "Synthetic Data Generation, Machine Learning and Temporal Generalization"
)


def _df_to_md(df: pd.DataFrame, max_rows: int = 20) -> str:
    sub = df.head(max_rows)
    cols = [str(c) for c in sub.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in sub.iterrows():
        vals = [str(r[c]).replace("|", "/").replace("\n", " ") for c in sub.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_verified_errata(out_path: Path) -> None:
    md = """# Verified Cross-Task Errata Ledger (TASK-16 to TASK-23)

All prior task reports (TASK-01 through TASK-23) remain **unmodified** on disk for audit immutability. This ledger consolidates every verified reporting erratum and clarification reconciled against locked manifests, tables, and unit fixtures.

| Erratum ID | Source Task | Original Statement / Issue | Reconciled Verified Truth | Verification Source |
|---|---|---|---|---|
| ERR-01 | TASK-16 | Dummy self-comparison bootstrap placeholder | Dummy vs. Dummy delta is identically `0.000000` (degenerate self-reference); kept distinct from real/synthetic paired bootstraps. | `configs/synthetic_utility_results_manifest.json` |
| ERR-02 | TASK-16 | SMOTENC joint generation duration | Recorded generation wall time reflects the 4-class joint `SMOTENC` utility pool call, not 4 separate single-class calls. | `reports/tasks/TASK_16_REPORT.md` |
| ERR-03 | TASK-19 | Projected vs. actual TabNet training duration | Pilot-based CPU projection (`2` epochs) is explicitly distinguished from measured 15-epoch wall time across folds and full-TRAIN. | `reports/tasks/TASK_19_REPORT.md` |
| ERR-04 | TASK-19 | Fold vs. Full-TRAIN TabNet parameter count | `T19-B_MEDIUM` has `25,664` parameters in 3-fold CV (smaller fold vocabularies) vs. `25,684` in full-TRAIN due to embedding table size differences. | `reports/tables/tabnet_architecture_comparison.csv`; `TASK_19_REPORT.md` |
| ERR-05 | TASK-21 | Real-only leader phrasing | `REF_L18_10_NO_WEATHER` (`0.273161`) is also a real-only candidate and exceeds 35-feature `REF_L18_01_REAL_B0` (`0.269112`) by `+0.004049` (calendar-week block bootstrap 95% CI straddles zero). | `reports/tables/final_test_model_metrics.csv`; `TASK_22_REPORT.md` |
| ERR-06 | TASK-21 | Severity 1 recall `<0.01` across all candidates | Not true for all 10 candidates: `REF_P17_01_REAL_B0` achieved Severity 1 recall `12 / 944 = 0.012712` (`>0.01`); the other 9 candidates were `<0.01`. | `reports/tables/final_test_minority_diagnostics.csv` |
| ERR-07 | TASK-21 | Severity 4 F1 leader distinction | Overall registered Severity 4 F1 leader is `SEC_DEV_L18_08_ROS` (`0.144504`); Primary CV-selected leader is `PRIM_LGBM_I20-L02_LGBM_ROS_W025` (`0.141302`). | `reports/tables/final_test_minority_diagnostics.csv` |
| ERR-08 | TASK-21 | Dummy macro trapezoidal PR-AUC = `0.625` | Verified via `fixture_6_dummy_constant_score_pr_erratum`: constant-score `precision_recall_curve` connects `(0, 1)` to `(1, prevalence)`, yielding trapezoid `(1+prevalence)/2` and macro mean `0.625` — a geometric endpoint artifact, NOT ranking skill (`AP = 0.2500`). | `tests/test_task22_error_analysis.py` |
| ERR-09 | TASK-21 | Execution time & single-run phrasing | `47.25s` is measured wall time of the successful TASK-21 run; cumulative time across two pre-scoring aborted technical-fix invocations is `NOT_MEASURED`. Described accurately as a **single frozen evaluation protocol** (registry/models/pipelines SHA-256 unchanged). | `configs/final_test_evaluation_manifest.json` |
| ERR-10 | TASK-22 | `Peak RAM: 0.0 MiB` | Dictionary key mismatch (`peak_rss_mib` vs `peak_process_ram_mib`). Corrected to **`TASK-22 Peak RAM = NOT_MEASURED`**. | `reports/tasks/TASK_23_REPORT.md` |
| ERR-11 | TASK-22 | Table count & runtimes | `configs/error_analysis_manifest.json` locks **14** CSV tables. Measured TASK-22 script runs were `16.09s` (initial) and `15.25s` (final polished). | `configs/error_analysis_manifest.json` |
| ERR-12 | TASK-23 | Geography gain share `46.45%` vs. top-3 sum `45.07%` | Verified from `lightgbm_grouped_feature_importance.csv`: `Start_Lng` (`16.4312%`) + `Start_Lat` (`15.2485%`) + `State` (`13.3890%`) = `45.0687%`, plus `Timezone` (`1.3803%`) = **`46.4490%`** total across all 4 Geography features. | `reports/tables/lightgbm_grouped_feature_importance.csv` |
"""
    out_path.write_text(md, encoding="utf-8")


def write_reproducibility_guide(out_path: Path, root: Path) -> None:
    md = """# Reproducibility Guide & Live Code Defense Architecture

## 1. Environment & Determinism Contract

- **Python:** `3.11.0` in a project-local virtual environment (`.venv`; create it with the setup steps in `README.md`).
- **Pinned Core Packages (Verified via `pip check`):** `numpy==2.3.3`, `pandas==2.3.3`, `scikit-learn==1.9.1`, `imbalanced-learn==0.14.2`, `duckdb==1.4.3`, `lightgbm==4.7.0`, `optuna==5.1.0`, `ctgan==0.13.0`, `torch==2.15.0+cpu`, `pytorch-tabnet==4.1.0`, `python-docx==1.2.0` (reporting only).
- **Determinism:** Fixed random seed (`42` primary; `43` TASK-14A recovery; `44` TASK-16 utility pools), sequential CPU execution (`<=4` threads), SHA-256 locked manifests (`configs/*.json`), and read-only audit hooks (`sys.addaudithook`) preventing leakage or overwrite of locked artifacts.

## 2. Verified Module Map for Live Code Defense

| Pipeline Stage | Verified Source File(s) | Key Functions / Classes | Defense Focus |
|---|---|---|---|
| Data Audit & Working Split | `src/01_data_audit.py` – `src/06_working_dataset_builder.py` | DuckDB streaming audit, `PCG64.choice` without replacement | Chronological split (`2016-2020`, `2020-2021`, `2022-2023`), zero overlap |
| Deterministic Preparation | `src/deterministic_preparation.py` | `prepare()` | Parsing, validity rules, `Weather_Timestamp <= Start_Time` guard |
| Missingness & Imputation | `src/08_academic_missingness.py`, `src/10_imputation_benchmark.py` | `B0` Median/Mode vs `A1` `IterativeImputer(BayesianRidge)` | R1/R2/R3 reconstruction NMAE/NRMSE, 29-vs-35 5% denominator |
| Unified Preprocessing | `src/unified_preprocessing.py` | `UnifiedPreprocessor`, `PreparedBatch`, `CompletedMixed` | Train-only fit, OHE (182 cols), TabNet IDs (35 cols), Robust+fallback scaling |
| Synthetic Generation | `src/13_smotenc_generation.py`, `src/14_ctgan_generation.py`, `src/14a_ctgan_sampling_recovery.py`, `src/ctgan_adapter.py` | Bounded conditional rejection sampling, donor exclusion (`raw_row_index=2638812`) | Matched 11,756 full-TRAIN + fold-local budgets; TASK-14A 909-row recovery |
| Fidelity & Utility | `src/15_synthetic_fidelity.py`, `src/16_synthetic_utility.py`, `src/utility_evaluation.py` | KS, Wasserstein, TVD, Corr Delta, TRTR/TSTR/ROS | `TSTR_WITH_FROZEN_REAL_PREPROCESSING` vs synthetic-only preprocessing |
| Model Training (3 Families) | `src/17_perceptron_training.py`, `src/18_lightgbm_optuna.py`, `src/19_tabnet_training.py`, `src/tabnet_utils.py` | `Perceptron.partial_fit`, `optuna` TPE 30 trials, `TabNetClassifier` | Expanding 3-fold temporal CV, explicit loss/sample weighting (no double weight) |
| Imbalance & Decision Policy | `src/20_imbalance_decision_policy.py`, `src/decision_policy_utils.py` | `apply_decision_policy()`, 540 OOF grid search | Minority FPR `<=0.01` guardrail, `P_IDENTITY` fallback, 10-candidate lock |
| Final Locked TEST | `src/21_final_test_evaluation.py`, `src/final_test_utils.py` | `task21_guard`, `transform_authorized_test_mixed_type`, `calendar_week_block_bootstrap_macro_f1` | Prediction SHA-256 lock BEFORE reading TEST `Severity` labels |
| Error & Drift Analysis | `src/22_error_analysis.py`, `src/error_analysis_utils.py` | `compute_group_metrics`, `compute_confidence_and_calibration`, `compute_model_agreement` | Label/Source/Covariate shift, absent 2023 classes, TASK-21 errata |
| Explainability & Masks | `src/23_feature_importance_explainability.py`, `src/explainability_utils.py` | `build_frozen_feature_lineage`, `compute_grouped_permutation_importance`, `compute_lightgbm_treeshap` | VALIDATION-only scope, TreeSHAP additivity (`<=3.20e-14`), TabNet 3-step masks |
| Final Academic Report | `src/24_final_report_builder.py`, `src/final_report_registries.py`, `src/final_report_documents.py` | Compliance audit, evidence reconciliation, DOCX/Markdown builder | Zero retraining/inference, verified errata, TASK-25 blueprint |

## 3. Recommended 3-Student Team Role Allocation (Per Instructor Rubric)

> **Note:** Actual student names, IDs, and internal work splits are not recorded in the repository; the allocation below is a **recommended alignment** with the instructor's `Tabular_Data_Classification_Project_HW.docx` rubric.

- **Student 1 — Data Architect & Quality Specialist (`[Student 1 Name / ID Placeholder]`):**
  - *Exclusive Oral Presenter (100% Oral Presentation — 16 pts):* Presents domain context (traffic-flow impact), dataset scale & quality (IQR, duplicates, 703.1 mph anomaly), temporal split & weather guard, MVI (B0 vs A1), SMOTENC vs CTGAN fidelity/utility, error/drift findings, and non-deployment business conclusions.
- **Student 2 — Classical & Tree-Based Model Specialist (`[Student 2 Name / ID Placeholder]`):**
  - *Code Presenter 1 (Live Code Defense — shared 16 pts):* Walks line-by-line through `deterministic_preparation.py`, `unified_preprocessing.py`, MVI pipelines, `17_perceptron_training.py` (`partial_fit` epoch loop), and `18_lightgbm_optuna.py` (30-trial TPE, Trial #15, `sample_weight` without double weighting).
- **Student 3 — TabNet & Comparative Analytics Specialist (`[Student 3 Name / ID Placeholder]`):**
  - *Code Presenter 2 (Live Code Defense — shared 16 pts):* Walks line-by-line through `19_tabnet_training.py` / `tabnet_utils.py` (sparsemax masks, `CrossEntropyLoss` weighting, `weights=0`), `21_final_test_evaluation.py` (prediction lock + calendar-week block bootstrap), `22_error_analysis.py`, and `23_feature_importance_explainability.py` (TreeSHAP additivity + GBDT vs TabNet mask figure).
"""
    out_path.write_text(md, encoding="utf-8")


def write_oral_defense_qa(out_path: Path) -> None:
    qa_items = [
        # 1-10: Dataset, Quality, Sampling, Leakage
        ("Q01", "What does the target variable Severity (1-4) actually measure?", "Severity sınıfları (1-4) tam olarak neyi ölçer?",
         "It measures traffic-flow impact of an already-occurred accident (1 = lowest traffic delay, 4 = highest traffic delay), NOT medical injury or fatality severity.",
         "Gerçekleşmiş bir kazanın trafik akışı üzerindeki etkisini ölçer (1 = en düşük trafik etkisi, 4 = en yüksek etki); tıbbi yaralanma veya ölüm sınıfı değildir."),
        ("Q02", "Why did you sample 250,000 rows from the 7,728,394-row raw dataset?", "7,728,394 satırlık ham veriden neden 250,000 satır örneklediniz?",
         "To ensure CPU-feasible deterministic execution of MICE, CTGAN, 30-trial Optuna LightGBM, and TabNet while exceeding the 20,000-row minimum by 12.5x via equal-probability PCG64 sampling without replacement within each temporal split.",
         "20,000 alt sınırını 12.5 kat aşarken MICE, CTGAN, 30 denemeli Optuna LightGBM ve TabNet'i CPU üzerinde deterministik ve tekrarlanabilir biçimde çalıştırabilmek için her zaman diliminde yerine koymadan eşit olasılıklı örnekleme yaptık."),
        ("Q03", "Why did you choose a chronological temporal split instead of a random train/test split?", "Neden rastgele bölme yerine zamansal (chronological) bölme seçtiniz?",
         "Accidents occur over time (2016–2023). Random splitting leaks future traffic/source patterns into training and hides real temporal distribution shift (TRAIN->TEST label TVD=0.2537).",
         "Kazalar zamana bağlıdır (2016–2023). Rastgele bölme gelecekteki trafik/kaynak desenlerini eğitime sızdırır ve gerçek zamansal kaymayı (TVD=0.2537) gizler."),
        ("Q04", "Why did you NOT delete statistical IQR outliers?", "İstatistiksel IQR aykırı değerlerini neden silmediniz?",
         "Extreme weather or traffic-impact readings (e.g., storms, low visibility) can be valid real-world events; deleting them biases minority Severity 4 cases. Only the unverified 703.1 mph Wind_Speed record (raw_row_index=2638812) was excluded from synthetic donor pools while preserved in real TRAIN.",
         "Aşırı hava veya görünürlük değerleri gerçek fırtına/kaza olayları olabilir; bunları silmek azınlık Severity 4 kayıtlarını bozar. Yalnızca doğrulanmamış 703.1 mph rüzgar kaydı gerçek TRAIN'de korunup sentetik donör havuzundan çıkarıldı."),
        ("Q05", "How did you handle zero-IQR features like Visibility(mi) and Precipitation(in)?", "Visibility ve Precipitation gibi IQR=0 olan özelliklerle nasıl başa çıktınız?",
         "When IQR = Q3 - Q1 = 0, standard 1.5*IQR fences flag every non-median value, and RobustScaler would divide by zero. Our UnifiedPreprocessor applies an explicit zero-IQR fallback to StandardScaler for those columns.",
         "IQR=0 olduğunda 1.5*IQR kuralı medyan dışı her değeri işaretler ve RobustScaler sıfıra böler. UnifiedPreprocessor bu sütunlarda otomatik olarak StandardScaler'a geri düşer (ROBUST_FALLBACK)."),
        ("Q06", "What is the timestamp-guarded weather policy and why is it necessary?", "Timestamp-guarded hava politikası nedir ve neden gereklidir?",
         "If Weather_Timestamp > Start_Time or is unknown, all 9 weather features are masked before any fit to prevent post-incident future leakage. Even Weather_Timestamp <= Start_Time does not prove real-time publication availability.",
         "Weather_Timestamp kaza anından sonraysa veya bilinmiyorsa gelecek sızıntısını önlemek için 9 hava özelliği maskelenir. Kaza öncesi zaman damgası bile gerçek zamanlı yayın erişimini garanti etmez."),
        ("Q07", "Why were 17 raw columns excluded from the 46-column dataset?", "46 sütunluk ham veriden neden 17 sütun çıkarıldı?",
         "IDs, End_Time/End_Lat/End_Lng/Distance(mi) (post-incident leakage), free-text Description/Street/Zipcode/Airport_Code, constant Country, and Source (diagnostic metadata only) were excluded to leave 29 leak-free base features.",
         "Kimlikler, kaza sonrası sızıntı içeren End_Time/End_Lat/End_Lng/Distance(mi), serbest metinler, sabit Country ve yalnız tanısal olan Source çıkarılarak 29 sızıntısız temel özellik bırakıldı."),
        ("Q08", "Are potential duplicates confirmed duplicates?", "Potansiyel tekrar eden kayıtlar kesin kopya mıdır?",
         "No. Without an external incident ID or police report key, records sharing time/location are flagged as potential repeated incidents rather than deleted as confirmed duplicates.",
         "Hayır. Dış bir polis/olay kimliği olmadığından aynı zaman/konumdaki kayıtlar kesin kopya olarak silinmeyip potansiyel tekrar olarak raporlandı."),
        ("Q09", "How did you prevent data leakage across temporal cross-validation folds?", "Zamansal çapraz doğrulama fold'larında veri sızıntısını nasıl önlediniz?",
         "Each expanding fold (60k/90k/120k fit -> 30k eval) has its own independently fitted UnifiedPreprocessor, imputer, encoder, scaler, class weights, and fold-local synthetic generator. Full-TRAIN artifacts are never used inside folds.",
         "Her genişleyen fold (60k/90k/120k -> 30k) kendi bağımsız imputer, encoder, scaler, sınıf ağırlığı ve fold-içi sentetik üreticisine sahiptir; Full-TRAIN artefaktları fold'lara taşınmaz."),
        ("Q10", "Why is the 5% missingness requirement marked CONDITIONAL instead of unconditional PASS?", "%5 eksik veri kriteri neden koşulsuz PASS yerine CONDITIONAL olarak işaretlendi?",
         "Natural + 124,546 injected missing cells = 362,500, which is exactly 5.00% of the 29-feature base schema (7,250,000 cells) but 4.1429% of the 35-feature post-engineering schema (8,750,000 cells). Timestamp masking is excluded from the academic bound.",
         "Doğal + 124,546 enjekte eksik hücre = 362,500; bu 29 temel özellikte tam %5.00 iken, 6 sıfır-eksikli döngüsel özellik eklendiğinde (35 özellik) %4.14'e düşer. Timestamp maskeleme akademik %5 hesabına katılmamıştır."),
        # 11-20: MVI, Encoding, Scaling, Synthetic Data
        ("Q11", "Why did IterativeImputer (A1) outperform Median/Mode (B0) in reconstruction but not always in classification?", "IterativeImputer (A1) yeniden yapılandırmada B0'ı geçtiği halde sınıflandırmada neden her zaman üstün olmadı?",
         "Lower numerical NMAE/NRMSE improves marginal weather recovery, but weather features carry weak incremental signal for traffic-impact Severity compared to geography and road attributes.",
         "Daha düşük NMAE/NRMSE hava değişkenlerini daha iyi tahmin eder ancak hava özellikleri trafik etkisi sınıflandırmasında coğrafya ve yol özelliklerine göre çok sınırlı ek sinyal taşır."),
        ("Q12", "Why did you encode Hour, DayOfWeek, and Month as Sin/Cos pairs?", "Hour, DayOfWeek ve Month değişkenlerini neden Sin/Cos çiftleri olarak kodladınız?",
         "Cyclical encoding preserves wrap-around continuity (e.g., 23:00 is adjacent to 00:00 and December to January) without imposing artificial linear jumps.",
         "Döngüsel kodlama 23:00–00:00 ve Aralık–Ocak gibi sınırların sürekliliğini yapay sıçrama olmadan korur."),
        ("Q13", "Why did Perceptron and LightGBM receive 182 CSR columns while TabNet received 35 dense columns?", "Perceptron ve LightGBM 182 CSR sütunu alırken TabNet neden 35 yoğun sütun aldı?",
         "Perceptron and LightGBM use One-Hot Encoding for nominal features (155 OHE + 12 Bool + 9 Num + 6 Cyclical = 182 CSR); TabNet natively learns categorical embeddings from integer category IDs (0 = unknown), keeping 35 dense features.",
         "Perceptron ve LightGBM nominal sütunlar için One-Hot Encoding (182 CSR) kullanır; TabNet ise tamsayı kategori ID'lerinden (0=bilinmeyen) kendi gömme (embedding) katmanlarını öğrendiği için 35 yoğun özellik alır."),
        ("Q14", "Why did SMOTENC achieve much higher statistical fidelity than CTGAN?", "SMOTENC neden istatistiksel sadakatte (fidelity) CTGAN'dan çok daha iyi çıktı?",
         "SMOTENC interpolates directly between k=5 nearest real neighbors (KS=0.0289, CorrDelta=0.0268), whereas CTGAN learns a deep generative distribution under a 30,000-row CPU cap and 50 epochs (KS=0.5142, CorrDelta=0.0932).",
         "SMOTENC doğrudan k=5 en yakın gerçek komşu arasında interpolasyon yapar (KS=0.0289), CTGAN ise 30,000 satırlık CPU sınırı ve 50 epoch altında derin dağılım öğrenmeye çalışır (KS=0.5142)."),
        ("Q15", "What happened in TASK-14 CTGAN and how did TASK-14A resolve it without cheating?", "TASK-14 CTGAN'da ne oldu ve TASK-14A bunu hile yapmadan nasıl çözdü?",
         "Under the initial 50x candidate budget, CTGAN had a 909-row Severity 1 shortfall (TASK-14 PARTIAL). TASK-14A loaded the exact frozen checkpoints with seed=43 (zero retraining, zero label overwrite, zero SMOTENC fallback) and completed all 909 valid Severity 1 rows via bounded rejection sampling.",
         "İlk 50x aday bütçesinde CTGAN 909 Severity 1 eksiğiyle PARTIAL kaldı. TASK-14A dondurulmuş checkpoint'leri yeniden eğitmeden, etiket değiştirmeden ve SMOTENC'e düşmeden seed=43 sınırlı red örneklemesiyle 909 geçerli kaydı tamamladı."),
        ("Q16", "What is the difference between TSTR_WITH_FROZEN_REAL_PREPROCESSING and synthetic-only preprocessing?", "TSTR_WITH_FROZEN_REAL_PREPROCESSING ile yalnız-sentetik ön-işleme arasındaki fark nedir?",
         "In primary TSTR, the classifier trains only on synthetic rows, but the shared imputer/encoder was fitted on real TRAIN; our separate sensitivity experiment fits preprocessing strictly on the synthetic utility pool for full transparency.",
         "Birincil TSTR'de sınıflandırıcı yalnız sentetik veride eğitilir ama ortak imputer/encoder gerçek TRAIN'de öğrenilmiştir; ek duyarlılık deneyinde ön-işleme de yalnızca sentetik havuzda öğrenilerek ayrı raporlandı."),
        ("Q17", "Does generating synthetic data automatically improve classification?", "Sentetik veri üretmek sınıflandırma performansını otomatik olarak artırır mı?",
         "No. On locked TEST, TabNet+SMOTENC gained +0.0216 Macro F1 over Real TabNet, while LightGBM+ROS (+0.0098) beat synthetic CTGAN and matched/exceeded SMOTENC. Effects are model- and shift-dependent.",
         "Hayır. Kilitli TEST'te TabNet+SMOTENC gerçek TabNet'e göre +0.0216 kazandırdı ama LightGBM'de basit ROS (+0.0098) sentetik yöntemleri geçti; etki modele ve dağılım kaymasına bağlıdır."),
        ("Q18", "Why did you include Random Oversampling (ROS) as a control alongside SMOTENC and CTGAN?", "SMOTENC ve CTGAN yanında neden Random Oversampling (ROS) kontrolü eklediniz?",
         "To test whether gains come from genuine synthetic interpolation/generation or simply from changing class frequencies. ROS matched exact class budgets and actually became the best observed LightGBM candidate on TEST (0.2789).",
         "Kazancın gerçek sentetik üretimden mi yoksa sadece sınıf frekansını artırmaktan mı geldiğini ayırt etmek için. ROS birebir aynı bütçeyle TEST'te en yüksek gözlenen LightGBM skorunu (0.2789) üretti."),
        ("Q19", "Why did you exclude raw_row_index=2638812 from synthetic donors but keep it in real TRAIN?", "raw_row_index=2638812 kaydını neden sentetik donörlerden çıkarıp gerçek TRAIN'de tuttunuz?",
         "Its 703.1 mph Wind_Speed would distort synthetic k-NN interpolations and GAN numeric ranges if used as a donor, while keeping it in real TRAIN preserves frozen preprocessing integrity.",
         "703.1 mph rüzgar değeri donör olarak kullanılırsa sentetik interpolasyon ve GAN aralıklarını bozar; gerçek TRAIN'de korunması ise dondurulmuş ön-işleme bütünlüğünü korur."),
        ("Q20", "How did you verify that synthetic records are physically valid?", "Sentetik kayıtların fiziksel olarak geçerli olduğunu nasıl doğruladınız?",
         "Hard domain checks enforced Lat in [-90,90], Lng in [-180,180], Humidity in [0,100], Pressure > 0, non-negative Visibility/Wind_Speed/Precipitation, valid TRAIN categories, and exact unit-circle cyclical consistency.",
         "Enlem/boylam, nem [0,100], pozitif basınç, negatif olmayan görünürlük/rüzgar/yağış, geçerli TRAIN kategorileri ve birim çember tutarlılığı otomatik kontrollerle doğrulandı."),
        # 21-30: Models, Imbalance, Decision Policy, Locked TEST
        ("Q21", "How was Perceptron trained across epochs without leaking validation data?", "Perceptron epoch'lar boyunca validation sızıntısı olmadan nasıl eğitildi?",
         "Via incremental partial_fit over deterministic per-epoch shuffles up to 30 epochs (checkpoints 1, 5, 10, 20, 30) across 3 temporal folds; ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs was selected strictly on mean CV Macro F1.",
         "3 zamansal fold üzerinde deterministik epoch karıştırmalarıyla partial_fit (1, 5, 10, 20, 30 kontrol noktaları) kullanıldı; ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epoch yalnızca ortalama CV Macro F1 ile seçildi."),
        ("Q22", "Why did LightGBM Trial #15 have 400 boosting iterations but 1,600 trees?", "LightGBM Trial #15'te neden 400 iterasyon ama 1,600 ağaç var?",
         "In 4-class multiclass GBDT, each boosting iteration fits 1 tree per class (400 x 4 = 1,600 trees).",
         "4 sınıflı çok-sınıflı GBDT'de her boosting iterasyonunda her sınıf için 1 ağaç eğitilir (400 x 4 = 1,600 ağaç)."),
        ("Q23", "Why did you disable early stopping during Optuna LightGBM tuning?", "Optuna LightGBM aramasında neden early stopping kullanmadınız?",
         "Using the same fold evaluation set for both early stopping and the Optuna trial objective introduces selection optimism; instead n_estimators was tuned directly as an Optuna hyperparameter.",
         "Aynı fold değerlendirme setini hem early stopping hem Optuna hedefi için kullanmak iyimserlik yanlılığı yaratır; bunun yerine n_estimators doğrudan Optuna parametresi olarak arandı."),
        ("Q24", "How did you verify TabNet's weights parameter and prevent double weighting?", "TabNet'in weights parametresini nasıl doğruladınız ve çift ağırlıklandırmayı nasıl önlediniz?",
         "We verified pytorch-tabnet's source code (weights!=0 triggers weighted random sampling), so we fixed weights=0 and passed normalized class weights explicitly to PyTorch CrossEntropyLoss aligned with [1->0, 2->1, 3->2, 4->3].",
         "Kaynak kodda weights!=0'ın ağırlıklı örnekleme yaptığını doğruladık; bu yüzden weights=0 sabitleyip normalize ağırlıkları doğrudan PyTorch CrossEntropyLoss'a [1->0, 2->1, 3->2, 4->3] sırasıyla verdik."),
        ("Q25", "Why did all CV-selected models fall back to P_IDENTITY in TASK-20 decision policy search?", "TASK-20 karar politikası aramasında neden tüm CV kazananları P_IDENTITY'ye geri döndü?",
         "Out of 540 OOF policy evaluations, 15 non-identity policies passed all false-positive protection rules (FPR <= 0.01 per fold, precision >= 2x prevalence, no fold loss > 0.02), and none improved the overall CV winners cleanly.",
         "540 OOF politikasından yalnızca 15'i yanlış pozitif koruma kurallarını (fold başına FPR <= 0.01, precision >= 2x prevalans) geçti ve genel CV kazananlarında kabul edilebilir net kazanç üretmedi."),
        ("Q26", "Why did Majority Dummy achieve 91.7% Accuracy on TEST while LightGBM got 65.2%?", "Majority Dummy TEST'te %91.7 doğruluk alırken LightGBM neden %65.2 aldı?",
         "Because Severity 2 rose to 91.69% of TEST records! Predicting Severity 2 for every accident gives 91.69% accuracy with 0% recall on Severity 1, 3, and 4 (Balanced Accuracy = 0.2500). That is why Macro F1 is our primary metric.",
         "Çünkü TEST kayıtlarının %91.69'u Severity 2! Her kazaya Severity 2 demek %91.69 doğruluk ama azınlık sınıflarda %0 recall (Balanced Accuracy=0.2500) verir. Bu nedenle birincil metriğimiz Macro F1'dir."),
        ("Q27", "Why is Dummy's macro trapezoidal PR-AUC equal to 0.625 when its Average Precision is 0.250?", "Dummy'nin Average Precision değeri 0.250 iken macro trapezoidal PR-AUC neden 0.625 çıktı?",
         "Verified in our unit fixture (Erratum #4): for constant scores, sklearn's precision_recall_curve connects (recall=0, precision=1) linearly to (recall=1, precision=prevalence), giving trapezoid area (1+prevalence)/2 and macro mean 0.625 — a geometric artifact, not skill.",
         "Unit fixture (Erratum #4) ile doğrulandı: sabit skorlarda precision_recall_curve (0,1) ile (1,prevalence) arasında doğrusal çizgi çizer ve (1+prevalence)/2 yamuk alanı (makro 0.625) üretir; bu sıralama becerisi değil geometrik artefakttır."),
        ("Q28", "Which model won on final locked TEST?", "Kilitli nihai TEST setinde hangi model kazandı?",
         "Among the 3 pre-registered Primary CV-selected families, LightGBM won (Macro F1 = 0.2688, ROC-AUC = 0.6189) over TabNet (0.2565) and Perceptron (0.1764). Across all 10 registered candidates, Secondary LightGBM ROS achieved the highest observed Macro F1 (0.2789).",
         "Önceden seçilmiş 3 birincil aile içinde LightGBM (Macro F1 = 0.2688, ROC-AUC = 0.6189), TabNet'i (0.2565) ve Perceptron'u (0.1764) geçti. 10 kayıtlı aday arasında en yüksek gözlenen skor Secondary LightGBM ROS'tur (0.2789)."),
        ("Q29", "Why did you run BOTH row-stratified and calendar-week block bootstraps on TEST?", "TEST üzerinde neden hem satır-bazlı hem takvim-haftası blok bootstrap çalıştırdınız?",
         "Row-level bootstrap assumes independent rows, which ignores temporal autocorrelation in accident feeds. Calendar-week block bootstrap (1,000 replicates) accounts for weekly temporal dependence and confirmed LightGBM > TabNet > Perceptron strictly above zero.",
         "Satır-bazlı bootstrap bağımsızlık varsayar ve zamansal otokorelasyonu yok sayar. Takvim-haftası blok bootstrap (1,000 tekrar) haftalık bağımlılığı korur ve LightGBM > TabNet > Perceptron üstünlüğünü sıfırın üzerinde doğruladı."),
        ("Q30", "How did you guarantee TASK-21 did not tune on TEST?", "TASK-21'de TEST üzerinde ayar yapılmadığını nasıl garanti ettiniz?",
         "All 10 candidates were locked in final_test_candidate_registry.json with SHA-256 checksums before TEST opened, all 10 prediction Parquets were written and SHA-256 locked BEFORE reading TEST Severity labels, and no model or policy was changed afterward.",
         "Tüm 10 aday TEST açılmadan önce SHA-256 ile kilitlendi, 10 tahmin Parquet dosyası gerçek TEST Severity etiketleri okunmadan önce diske yazılıp kilitlendi ve sonrasında hiçbir ayar değiştirilmedi."),
        # 31-45: Error Analysis, Temporal Shift, Explainability, Code Defense
        ("Q31", "Why did Severity 1 performance collapse so severely on TEST?", "Severity 1 performansı TEST üzerinde neden bu kadar sert çöktü?",
         "Severity 1 OvR ROC-AUC fell from 0.708 (VAL) to 0.433 (TEST) in LightGBM and 0.769 to 0.495 in TabNet — proving ranking degradation under severe temporal/source shift (Source1 jumped 27.5%->88.1%, and 2023-01..03 had zero Severity 1 records).",
         "Severity 1 OvR ROC-AUC değeri LightGBM'de 0.708'den 0.433'e, TabNet'te 0.769'dan 0.495'e düştü. Bu durum yalnızca eşik değil, ağır zamansal/kaynak kayması (Source1 %27.5->%88.1, 2023'te 0 Severity 1) altında sıralama çöküşünü kanıtlar."),
        ("Q32", "Can you claim that Source feed changes CAUSED the Severity 1 collapse?", "Kaynak (Source) değişiminin Severity 1 çöküşüne KESİN OLARAK neden olduğunu söyleyebilir misiniz?",
         "No. Source shift is an OBSERVED co-occurring shift and a PLAUSIBLE_EXPLANATION, but because external feed labeling policies were not independently audited, causal attribution remains NOT_ESTABLISHED.",
         "Hayır. Source kayması gözlemlenmiş (OBSERVED) bir değişim ve makul bir açıklamadır (PLAUSIBLE_EXPLANATION), ancak dış etiketleme politikaları doğrulanamadığı için kesin nedensellik kanıtlanmamıştır (NOT_ESTABLISHED)."),
        ("Q33", "Why did No-Weather LightGBM (0.2732) slightly edge 35-feature Weather LightGBM (0.2691) on TEST?", "No-Weather LightGBM (0.2732) TEST'te 35 özellikli Weather LightGBM'i (0.2691) neden hafifçe geçti?",
         "Under heavy timestamp masking (~48% of weather cells masked) and weather covariate shift (Weather_Condition TVD=0.476), weather adds minimal incremental signal (Weather bundle permutation drop = +0.0027) and the +0.0040 TEST delta straddles zero on block bootstrap.",
         "Yoğun zaman-damgası maskelemesi ve hava dağılım kayması (Weather_Condition TVD=0.476) altında hava paketi permütasyon etkisi çok küçüktür (+0.0027); +0.0040 fark blok bootstrap'ta sıfırı kesmektedir."),
        ("Q34", "Do state-level error rates show which US states have the most dangerous roads?", "Eyalet bazlı hata oranları ABD'deki en tehlikeli yolları mı gösterir?",
         "Absolutely not. State error rates (e.g., CA 15.0%, FL 34.4%, VA 61.4%) reflect model misclassification under class/source shift, NOT road safety or crash risk.",
         "Kesinlikle hayır. Eyalet hata oranları (CA %15.0, FL %34.4, VA %61.4) yol güvenliği veya kaza riskini değil, sınıf/kaynak kayması altındaki model hata yoğunluğunu gösterir."),
        ("Q35", "What does the 3-model agreement analysis reveal?", "Üçlü model uyum (agreement) analizi neyi ortaya koyuyor?",
         "All 3 primary models are simultaneously wrong on 9,162 TEST records (18.32%), including 98.4% of Severity 1 (929/944) and 50.6% of Severity 4 (618/1,222) — showing shared structural difficulty rather than isolated single-model noise.",
         "Üç birincil model 9,162 TEST kaydında (%18.32) aynı anda yanılıyor; buna Severity 1'in %98.4'ü ve Severity 4'ün %50.6'sı dahil. Bu durum tekil model gürültüsünden ziyade ortak yapısal zorluğu gösterir."),
        ("Q36", "How do LightGBM and TabNet differ in 'what the models look at'?", "LightGBM ve TabNet 'neye baktıkları' açısından nasıl ayrışıyor?",
         "LightGBM distributes gain across many features (46.45% Geography across Start_Lng, Start_Lat, State, Timezone + temporal/road/weather), whereas TabNet's sparsemax masks zero out ~90–92% of features per step, selecting only 2.6–3.7 active features per incident.",
         "LightGBM kazancını geniş bir özellik setine yayarken (%46.45 coğrafya + zaman/yol/hava), TabNet'in sparsemax maskeleri her adımda özelliklerin %90–92'sini sıfırlayarak olay başına yalnızca 2.6–3.7 aktif özellik seçer."),
        ("Q37", "How did you verify LightGBM TreeSHAP correctness?", "LightGBM TreeSHAP doğruluğunu nasıl kanıtladınız?",
         "Using native LightGBM pred_contrib=True on VALIDATION (n=512), we verified exact raw-margin additivity base_value + sum(SHAP) = raw_score to within 2.04e-14 (Primary) and 3.20e-14 (Real-Only), and grouped OHE contributions signed-first before taking mean(|.|).",
         "VALIDATION (n=512) üzerinde LightGBM pred_contrib=True ile base_value + sum(SHAP) = raw_score toplanabilirliğini 2.04e-14 / 3.20e-14 hassasiyetle doğruladık ve OHE sütunlarını önce işaretli toplayıp sonra mutlak ortalama aldık."),
        ("Q38", "Why did you compute SHAP and permutation importance on VALIDATION instead of TEST?", "SHAP ve permutation importance neden TEST yerine VALIDATION üzerinde hesaplandı?",
         "To strictly uphold TEST_EVALUATION_COMPLETED / NO_FURTHER_TUNING_ON_TEST governance — zero new inference or perturbation was run on TEST after TASK-21.",
         "TEST_EVALUATION_COMPLETED ve NO_FURTHER_TUNING_ON_TEST yönetişimini korumak için; TASK-21 sonrası TEST üzerinde sıfır yeni çıkarım veya permütasyon yapılmıştır."),
        ("Q39", "Does high feature importance or SHAP prove causal accident mechanisms?", "Yüksek özellik önemi veya SHAP nedensel kaza mekanizmasını kanıtlar mı?",
         "No. Tree gain, linear coefficients, sparsemax attention, TreeSHAP, and permutation drops are predictive diagnostics subject to correlation and cardinality biases; none establish causality.",
         "Hayır. Ağaç kazancı, katsayılar, sparsemax maskeleri, TreeSHAP ve permütasyon düşüşleri korelasyon ve kardinalite yanlılığına açık tahminsel tanılardır; nedensellik kanıtlamaz."),
        ("Q40", "Is this system ready for operational emergency dispatch or traffic deployment?", "Bu sistem operasyonel acil sevk veya trafik yönetimi için kullanıma hazır mı?",
         "No — explicitly NOT_READY_FOR_OPERATIONAL_DEPLOYMENT due to low Macro F1 (0.2688–0.2789), Severity 1 collapse, uncalibrated probabilities (ECE 0.018–0.126), weather timestamp ambiguity, and strong temporal drift. Suitable for retrospective research only.",
         "Hayır — düşük Macro F1 (0.2688–0.2789), Severity 1 çöküşü, kalibre edilmemiş olasılıklar, hava zaman damgası belirsizliği ve ağır zamansal kayma nedeniyle operasyonel dağıtıma hazır değildir; yalnız geriye dönük araştırma içindir."),
        ("Q41", "How does UnifiedPreprocessor guarantee zero leakage in Python?", "UnifiedPreprocessor Python kodunda sıfır sızıntıyı nasıl garanti ediyor?",
         "In src/unified_preprocessing.py, fit() checks batch.role == 'TRAIN'/'FOLD_TRAIN' and exact index equality against authorized fit_ids, while transform() rejects unauthorized rows and never refits imputers, encoders, or scalers.",
         "src/unified_preprocessing.py içinde fit() yalnızca yetkili TRAIN/FOLD_TRAIN rolünü ve tam fit_ids indeksini kabul eder; transform() yetkisiz satırları reddeder ve hiçbir dönüştürücüyü yeniden fit etmez."),
        ("Q42", "How did you handle sparse OHE matrices efficiently during grouped permutation?", "Grouped permutation sırasında seyrek OHE matrislerini nasıl verimli işlediniz?",
         "In src/explainability_utils.py, we kept matrices sparse (no dense OHE conversion), permuted entire OHE/cyclical column blocks together using shared row permutations via scipy.sparse.hstack, and restored exact column order in O(nnz).",
         "src/explainability_utils.py içinde matrisleri yoğunlaştırmadan (dense çevirmeden), tüm OHE/döngüsel blokları paylaşılan satır permütasyonlarıyla scipy.sparse.hstack üzerinden birlikte karıştırıp O(nnz) sürede sütun sırasını koruduk."),
        ("Q43", "Why did you include an explicit Errata section instead of silently editing old reports?", "Eski raporları sessizce düzeltmek yerine neden açık bir Errata bölümü eklediniz?",
         "Scientific auditability requires preserving immutable historical logs and reconciling discrepancies transparently (e.g., TASK-22 Peak RAM key mismatch -> NOT_MEASURED, TASK-21 Dummy PR-AUC=0.625 endpoint artifact).",
         "Bilimsel denetlenebilirlik geçmiş kayıtların değiştirilmemesini ve tutarsızlıkların (ör. TASK-22 Peak RAM anahtar uyuşmazlığı, Dummy PR-AUC=0.625 artefaktı) şeffaf biçimde belgelenmesini gerektirir."),
        ("Q44", "Why did LightGBM Gain and TabNet Global Importance have moderate Spearman correlation (0.27) while their Permutation ranks agreed more strongly (0.58)?", "LightGBM Gain ile TabNet Global Importance Spearman korelasyonu düşükken (0.27) Permutation sıralamaları neden daha uyumlu (0.58)?",
         "Native metrics measure different internal quantities (split gain vs sparsemax attention), whereas grouped Macro F1 permutation evaluates both models on the exact same external VALIDATION performance drop.",
         "Yerel metrikler farklı iç nicelikleri (bölünme kazancı vs sparsemax dikkati) ölçerken, ortak grouped Macro F1 permutation her iki modeli aynı dış VALIDATION performans düşüşü üzerinden değerlendirir."),
        ("Q45", "What are the highest-priority future research directions?", "En öncelikli gelecek araştırma yönleri nelerdir?",
         "Source-aware domain adaptation or temporal re-weighting, post-hoc probability calibration on a dedicated chronological calibration split, richer roadway/traffic-volume features (speed limit, lane count), and periodic temporal retraining protocols.",
         "Kaynak-duyarlı alan uyarlaması veya zamansal yeniden ağırlıklandırma, ayrı bir kronolojik kalibrasyon setinde olasılık kalibrasyonu, yol/trafik hacmi öznitelikleri ve periyodik zamansal yeniden eğitim protokolleri."),
    ]
    lines = ["# Oral Defense Q&A Bank (45 Bilingual EN / TR Questions)", ""]
    for qid, qen, qtr, aen, atr in qa_items:
        lines.extend([
            f"### {qid}. {qen}",
            f"**TR Soru:** {qtr}",
            f"- **EN Answer:** {aen}",
            f"- **TR Cevap:** {atr}",
            "",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_task25_blueprint(out_path: Path) -> int:
    """Write a comprehensive 50-slide presentation blueprint for TASK-25."""
    slides = [
        (1, "Title & Project Scope", "End-to-end imbalanced tabular ML study on US Accidents traffic-impact severity.", "250k sampled from 7.73M raw; 3 model families; 2 synthetic methods", "None (Title Slide)", "TASK-01, TASK-24", "Proje başlığını, ekip rollerini ve hedefin trafik akışı etkisi olduğunu vurgula.", "Q01"),
        (2, "Business Domain & Motivation", "Predicting traffic-flow impact (Severity 1-4) of already-occurred incidents.", "NOT accident occurrence, injury, or mortality prediction", "None (Domain Diagram)", "TASK-01, TASK-24", "Trafik yönetimi ve geriye dönük analiz odağını netleştir.", "Q01"),
        (3, "Scope & Hard Project Constraints", "Strict adherence to instructor bounds and leakage-free governance.", ">=20k rows (250k), >=20 features (35), >=30% non-numeric, 4 classes, 6 plots", "reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv", "TASK-24", "Hocanın zorunlu kısıtlarına uyum ve %5 eksik veri koşulunu özetle.", "Q10"),
        (4, "Dataset Provenance & Authenticity", "Real-world streaming traffic API data (Moosavi et al.), NOT manually entered.", "7,728,394 raw rows x 46 cols (2.85 GiB); 2016-01 to 2023-03", "configs/working_dataset_manifest.json", "TASK-01, TASK-02", "Verinin gerçek trafik API akışlarından toplandığını açıkla.", "Q02"),
        (5, "Dataset Preview: Real-World Accident Samples", "Representative anonymized accident records showing mixed types.", "Real samples from TRAIN (no IDs/streets/exact coords in slide)", "reports/tables/presentation_real_samples.csv (or TASK-02 samples)", "TASK-02", "Sayısal, kategorik ve boolean karışımını gerçek örneklerle göster.", "Q07"),
        (6, "Attribute Dictionary & Target Semantics", "29 leak-free base attributes + 6 engineered cyclical features = 35.", "17 raw columns excluded (End_Time, Distance, Description, ID, Source)", "configs/feature_policy.json", "TASK-04", "Neden 17 sütunun sızıntı veya kimlik olarak çıkarıldığını anlat.", "Q07"),
        (7, "Variable-Value Summary Table", "Cardinality, data types, and observed ranges across all base features.", "9 numeric, 8 nominal (State=49, Weather=70), 12 Boolean", "configs/model_representation_manifest.json", "TASK-02, TASK-11", "Kategorik kardinalite ve veri tiplerini tablo üzerinden özetle.", "Q13"),
        (8, "Python describe() Output & Statistical Profile", "Summary statistics of numerical predictors (central tendency & spread).", "NOTE FOR TASK-25: Capture clean rendered Python describe() image from verified CSV; do NOT label raw text as screenshot.", "reports/tables/train_iqr_summary.csv", "TASK-02, TASK-07", "TASK-25'te doğrulanmış CSV'den temiz Python describe() görseli üretilecek.", "Q04"),
        (9, "Data Quality Audit: Duplicates, Validity & Variance", "Systematic structural validation without arbitrary row deletion.", "0 confirmed duplicates deleted; 703.1 mph Wind_Speed flagged; Country constant", "data/interim/prepared/validity_audit_flags.parquet", "TASK-05, TASK-07", "Potansiyel tekrarlar ile kesin kopya ayrımını vurgula.", "Q08"),
        (10, "Data Distributions: Skewness & Class Imbalance", "Extreme class imbalance (1:161 in TRAIN) and skewed weather distributions.", "TRAIN: Sev1=631, Sev2=101,671, Sev3=43,082, Sev4=4,616", "reports/figures/eda/numerical_histograms_central.png", "TASK-03", "Sınıf dengesizliğinin neden Accuracy'yi anlamsız kıldığını açıkla.", "Q26"),
        (11, "Outliers & IQR Analysis (Instructor Question)", "Exact IQR = Q3-Q1, 1.5*IQR fences, and zero-IQR edge cases.", "Visibility & Precipitation have IQR=0; 47,575 IQR-flagged cells in dev", "reports/tables/train_iqr_summary.csv", "TASK-07", "Hocanın 'IQR değeriniz kaç?' sorusuna tam tablo ile cevap ver.", "Q05"),
        (12, "Why We Did Not Delete Outliers", "Preserving valid extreme weather/traffic events protects minority Severity 4.", "703.1 mph Wind_Speed kept in real TRAIN, excluded from synthetic donors only", "reports/tables/train_iqr_summary.csv", "TASK-07, TASK-13", "Aykırı değerleri silmemenin bilimsel gerekçesini net anlat.", "Q04"),
        (13, "Temporal Split vs. Random Split", "Strict chronological partitioning prevents future leakage.", "TRAIN 2016-2020 (150k), VAL 2020-2021 (50k), TEST 2022-2023 (50k); 0 overlap", "configs/working_dataset_manifest.json", "TASK-06", "Neden zamana göre böldüğümüzü ve 3 genişleyen CV fold'unu açıkla.", "Q03"),
        (14, "Timestamp-Guarded Weather Leakage Prevention", "Masking weather recorded AFTER Start_Time or with unknown timestamps.", "TRAIN masked=566,379 cells; VAL=217,679; TEST=217,499", "configs/guarded_dataset_manifest.json", "TASK-07", "Kaza sonrası hava verisinin nasıl sızıntı yaratacağını göster.", "Q06"),
        (15, "Missing Value Analysis & Academic 5% Bound", "Natural, timestamp-masked, and 124,546 systematically injected NaNs.", "29-base: 362,500/7.25M = 5.00% (PASS); 35-eng: 4.14% (CONDITIONAL)", "configs/academic_missingness_manifest.json", "TASK-08", "29 vs 35 özellik payda farkını dürüstçe açıkla.", "Q10"),
        (16, "Mandatory Plot 1: Missingness Heatmap & Dendrogram", "Co-missingness structure across weather and twilight features.", "Weather variables cluster tightly under timestamp guard", "reports/figures/missingness/guarded_missingness_correlation_heatmap.png; missingness_dendrogram.png", "TASK-08", "Zorunlu 1. grafik: Eksiklik korelasyon haritası ve dendrogram.", "Q10"),
        (17, "Imputation Strategy: B0 vs. A1 (MICE)", "Median/Mode baseline (B0) vs. IterativeImputer BayesianRidge (A1).", "Evaluated across R1 MCAR, R2 MAR, and R3 Weather-block holdouts", "reports/tasks/TASK_10_REPORT.md", "TASK-09, TASK-10", "Basit medyan/mod ile ileri MICE yaklaşımını karşılaştır.", "Q11"),
        (18, "Imputation: What We Learned", "Better numerical reconstruction does not guarantee better classification.", "A1 had max_iter=10 convergence warnings; B0 remained competitive downstream", "reports/tasks/TASK_10_REPORT.md", "TASK-10", "İleri MVI'nın neden her zaman sınıflandırmayı sıçratmadığını açıkla.", "Q11"),
        (19, "Feature Engineering: Encoding & Cyclical Time", "Model-specific representations from 29 base + 6 cyclical features.", "OHE 182 CSR (Perceptron/LightGBM) vs. 35 native IDs (TabNet)", "configs/model_representation_manifest.json", "TASK-11", "Sin/Cos döngüsel zaman ve model bazlı kodlama ayrımını göster.", "Q12"),
        (20, "Scaling & Zero-IQR Fallback (Before/After)", "RobustScaler with automatic StandardScaler fallback on zero-IQR columns.", "LightGBM uses unscaled numeric values; Perceptron & TabNet use ROBUST_FALLBACK", "configs/preprocessing_pipeline_manifest.json", "TASK-11, TASK-12", "Scaling öncesi/sonrası farkını ve sıfır-IQR önlemini açıkla.", "Q05"),
        (21, "End-to-End Leak-Free Preprocessing Pipeline", "UnifiedPreprocessor enforces fit-on-TRAIN-only and fold isolation.", "P0_PRIMARY_B0 (182/35), C0_NO_WEATHER (81/26), 3 fold-local pipelines", "reports/figures/pipeline/end_to_end_preprocessing_pipeline.png", "TASK-12", "Veri sızıntısını kod düzeyinde engelleyen pipeline mimarisini anlat.", "Q41"),
        (22, "Synthetic Data Generation: SMOTENC vs. CTGAN", "Two distinct mixed-type generators on identical eligible donor pools.", "11,756 full-TRAIN synthetic (2,524 Sev1 + 9,232 Sev4 -> 161,756); fold-local budgets", "configs/synthetic_augmentation_budget.json", "TASK-13, TASK-14", "SMOTENC (k-NN) ile CTGAN (derin GAN) yöntem farkını özetle.", "Q14"),
        (23, "CTGAN Training & TASK-14A Checkpoint Recovery", "Honest reporting of TASK-14 909-row Sev1 shortfall and recovery.", "50 epochs, 30k CPU fit cap; TASK-14A recovered 909 valid rows (seed=43, NO retraining)", "configs/ctgan_sampling_recovery_manifest.json", "TASK-14, TASK-14A", "TASK-14 PARTIAL durumunu gizlemeden TASK-14A kurtarmasını anlat.", "Q15"),
        (24, "Mandatory Plot 2: Synthetic Fidelity (KDE/Hist)", "SMOTENC closely tracks real marginals; CTGAN shows mode smoothing.", "KS: SMOTENC 0.0289 vs CTGAN 0.5142; Norm-W: 0.0414 vs 0.2598", "reports/figures/synthetic_fidelity/01_real_vs_synthetic_numerical_kde_histogram.png", "TASK-15", "Zorunlu 2. grafik: Gerçek vs. sentetik dağılım karşılaştırması.", "Q14"),
        (25, "Mandatory Plot 3: Synthetic Structure (Corr Delta)", "Absolute Correlation Difference Matrix |Corr_Real - Corr_Synthetic|.", "Mean |CorrDelta|: SMOTENC 0.0268 vs CTGAN 0.0932; TVD: 0.0421 vs 0.1005", "reports/figures/synthetic_fidelity/02_absolute_correlation_difference_matrix.png", "TASK-15", "Zorunlu 3. grafik: Korelasyon fark matrisi ısı haritası.", "Q14"),
        (26, "Synthetic Data: Utility (TRTR, TSTR & ROS)", "Fixed LightGBM utility across 8,000-row 4-class pools and augmentation.", "VAL Macro F1: Real 0.3048, +SMOTENC 0.3128, +ROS 0.3103, +CTGAN 0.3012", "configs/synthetic_utility_results_manifest.json", "TASK-16", "Yüksek istatistiksel sadakatin otomatik utility garantilemediğini vurgula.", "Q17"),
        (27, "Model 1: Perceptron Baseline & Epoch Tuning", "Incremental OvR partial_fit over 12 configs x 5 epoch checkpoints.", "Selected ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs; CV winner P17-06_ROS (0.2953)", "configs/perceptron_experiment_manifest.json", "TASK-17", "Perceptron'un epoch bazlı öğrenme eğrisi ve seçim sürecini anlat.", "Q21"),
        (28, "Model 2: LightGBM & 30-Trial Optuna TPE", "Sequential Optuna optimization on 3 expanding temporal folds.", "Trial #15: n_estimators=400 (1,600 trees), lr=0.1606, depth=6, leaves=28; CV=0.3668", "reports/figures/lightgbm/02_optuna_optimization_history.png", "TASK-18", "30 denemeli Optuna optimizasyonunu ve 400 iterasyon = 1,600 ağaç detayını anlat.", "Q22"),
        (29, "Model 3: TabNet Architecture & Training", "Controlled Compact vs. Medium comparison with sparsemax masks.", "T19-B_MEDIUM (n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 full-TRAIN params)", "reports/tables/tabnet_architecture_comparison.csv", "TASK-19", "TabNet mimari seçimini ve weights=0 + CrossEntropyLoss tasarımını anlat.", "Q24"),
        (30, "Training Summary: Epochs, Settings & Runtime", "Side-by-side comparison of winning hyperparameters and training budgets.", "Perceptron 20 ep; LightGBM 400 iter; TabNet 15 ep (CPU <=4 threads)", "reports/final/FINAL_RESOURCE_USAGE.csv", "TASK-17–19", "Her modelin ne kadar eğitildiğini ve hangi ayarın kazandığını özetle.", "Q23"),
        (31, "Handling Class Imbalance & Decision Policies", "Comparing weighting, ROS, SMOTENC, CTGAN, and 540 OOF multiplier policies.", "15/540 policies passed FPR<=0.01 guardrail; all CV winners kept P_IDENTITY", "configs/imbalance_decision_policy_manifest.json", "TASK-20", "Dengesiz veri stratejilerinin zayıf ve güçlü modellerdeki farklı etkisini anlat.", "Q25"),
        (32, "Final Locked TEST Protocol & 10 Candidates", "Single frozen evaluation protocol on 50,000 unseen 2022-2023 records.", "Predictions SHA-256 locked BEFORE reading TEST labels; 0 TEST tuning", "configs/final_test_evaluation_manifest.json", "TASK-21", "TEST izolasyonunu ve 10 kilitli adayın rol ayrımını açıkla.", "Q30"),
        (33, "Final TEST Results: All 10 Candidates", "Primary winner vs. Best Observed vs. Real-Only vs. Majority Dummy.", "Primary: LGBM 0.2688 > TabNet 0.2565 > Perc 0.1764; Best Obs: LGBM ROS 0.2789; No-Weather 0.2732", "reports/figures/final_test/04_all_registered_candidates_macro_f1.png", "TASK-21", "Birincil kazanan ile en yüksek gözlenen aday ayrımını net sun.", "Q28"),
        (34, "Mandatory Plot 5a: Combined Multiclass OvR ROC", "LightGBM leads clearly on Severity 3 (0.719) & 4 (0.738); TabNet in between.", "Macro ROC-AUC: LGBM 0.6189, TabNet 0.5871, Perc 0.5035; Sev1 <0.50", "reports/figures/final_test/06_combined_multiclass_ovr_roc_curves.png", "TASK-21", "Zorunlu 5a grafiği: Çok-sınıflı OvR ROC eğrileri.", "Q28"),
        (35, "Mandatory Plot 5b: Combined Precision-Recall", "AP and trapezoidal PR-AUC reported separately; Dummy 0.625 explained.", "Macro AP: LGBM 0.2766, TabNet 0.2643, Perc 0.2472, Dummy 0.2500", "reports/figures/final_test/07_combined_precision_recall_curves.png", "TASK-21", "Zorunlu 5b grafiği: PR eğrileri ve Dummy 0.625 artefakt uyarısı.", "Q27"),
        (36, "Mandatory Plot 6: 3-Model Confusion Matrix Grid", "Row-normalized confusion matrices on shared 0-1 color scale.", "83-90% of Sev1 collapses into Sev2; LGBM recalls 28.2% of Sev4 & 52% of Sev3", "reports/figures/final_test/08_three_model_normalized_confusion_matrix_grid.png", "TASK-21", "Zorunlu 6. grafik: Üç modelin yan yana normalize karmaşıklık matrisi.", "Q26"),
        (37, "Paired Bootstrap Uncertainty Intervals", "Row-stratified and calendar-week block bootstraps (1,000 replicates).", "LGBM > TabNet > Perc strictly >0; TabNet SMOTENC +0.0216 & LGBM ROS +0.0098 >0", "reports/figures/final_test/12_paired_macro_f1_difference_intervals.png", "TASK-21", "Takvim-haftası blok bootstrap'ın zamansal bağımlılığı nasıl koruduğunu açıkla.", "Q29"),
        (38, "Temporal Generalization: CV -> VAL -> TEST", "Consistent performance decay under chronological shift.", "LGBM: CV 0.3800 -> VAL 0.3107 -> TEST 0.2688; TabNet: 0.3254 -> 0.2864 -> 0.2565", "reports/tables/final_test_temporal_generalization.csv", "TASK-21", "Zaman ilerledikçe performans düşüşünü şeffaf biçimde göster.", "Q03"),
        (39, "Error Analysis: Misclassification Taxonomy", "Dominant errors are 2->3/4 spillover and minority 1/3/4 -> 2 collapse.", "Primary LGBM top pairs: 2->3 (11,125), 2->4 (3,203), 1->2 (850)", "reports/figures/error_analysis/01_top_misclassification_pairs.png", "TASK-22", "En sık hata çiftlerini ve yanlış alarm (FP) maliyetini anlat.", "Q35"),
        (40, "Temporal Label Shift & Absent 2023 Classes", "Severe class prior shift from TRAIN to TEST and zero Sev1/3 in 2023.", "Label TVD=0.2537; Sev2 67.8%->91.7%; 2023-01..03 absent Sev1 & Sev3", "reports/figures/error_analysis/02_temporal_class_distribution_shift.png", "TASK-22", "2023 aylarında Severity 1 ve 3'ün tamamen yok olduğunu göster.", "Q31"),
        (41, "Source Mix Shift & Diagnostic Error Rates", "Source1 rose from 27.5% (TRAIN) to 88.1% (TEST) — metadata only.", "Plausible explanation for drift, NOT proven causal label policy change", "reports/figures/error_analysis/05_source_specific_error_analysis.png", "TASK-22", "Source kayması ile nedensellik sınırını dikkatle ayır.", "Q32"),
        (42, "Severity 1 Ranking Collapse (VAL -> TEST)", "Score distribution shift proves ranking failure, not just thresholding.", "Sev1 ROC-AUC: LGBM 0.708->0.433; TabNet 0.769->0.495", "reports/figures/error_analysis/11_severity1_score_distribution_shift.png", "TASK-22", "Eşik ayarının tek başına neden Severity 1'i kurtaramadığını göster.", "Q31"),
        (43, "Three-Model Agreement & Shared Failures", "18.3% of TEST records are missed by ALL three primary models.", "All-3-wrong=9,162 (Sev1 98.4%, Sev4 50.6%); All-3-right=13,627 (27.3%)", "reports/figures/error_analysis/12_model_agreement_and_shared_errors.png", "TASK-22", "Hataların tekil model değil ortak veri/kayma sorunu olduğunu vurgula.", "Q35"),
        (44, "Weather Missingness & No-Weather Control", "Error rates by timestamp availability and paired Weather vs No-Weather.", "No-Weather LGBM (0.2732) vs Real B0 (0.2691): delta=+0.0040 (CI straddles 0)", "reports/figures/error_analysis/07_weather_missingness_and_classification_errors.png", "TASK-22", "Hava verisinin kısıtlı artımlı katkısını kontrollü kıyaslamayla anlat.", "Q33"),
        (45, "Mandatory Plot 4: What the Models Look At (GBDT vs TabNet)", "LightGBM spreads gain broadly; TabNet selects ~3 sparse features/step.", "LGBM Geo gain=46.45% (Lng 16.4%, Lat 15.2%, State 13.4%, TZ 1.4%); TabNet sparsity ~91%", "reports/figures/explainability/06_gbdt_feature_importance_vs_tabnet_masking.png", "TASK-23", "Zorunlu 4. grafik: LightGBM vs TabNet adım-bazlı maske karşılaştırması.", "Q36"),
        (46, "Common Grouped & Bundle Permutation Importance", "Shared VALIDATION (n=10,000, 3x) performance-based ranking.", "Geography drop: LGBM +0.0610, TabNet +0.0276, Perc +0.0280; Weather <= +0.0093", "reports/figures/explainability/08_feature_bundle_importance.png", "TASK-23", "Coğrafya paketinin açık ara baskınlığını ortak metrikle göster.", "Q44"),
        (47, "Native LightGBM TreeSHAP (Raw Margin Additivity)", "Class-specific signed-first SHAP on VALIDATION (n=512).", "Additivity max_dev <= 3.20e-14; Sev1 top: Month & Start_Lat; Sev4 top: State & Hour", "reports/figures/explainability/09_class_specific_shap_summary.png", "TASK-23", "SHAP'ın ham log-odds marjı olduğunu ve nedensellik olmadığını belirt.", "Q37"),
        (48, "Verified Errata & Methodological Transparency", "Open audit of minor reporting discrepancies across 23 tasks.", "TASK-21 Dummy PR-AUC=0.625, REF_P17 Sev1=0.0127; TASK-22 Peak RAM=NOT_MEASURED", "reports/final/VERIFIED_ERRATA.md", "TASK-24", "Bilimsel şeffaflık ve değiştirilemez denetim izi yaklaşımını özetle.", "Q43"),
        (49, "Business Conclusions & Deployment Readiness", "Retrospective traffic-impact research ONLY — NOT ready for deployment.", "NOT_READY_FOR_OPERATIONAL_DEPLOYMENT; uncalibrated scores & drift", "reports/final/FINAL_ACADEMIC_REPORT_EN.md", "TASK-24", "İş sonuçlarını, sınırları ve neden canlı dağıtım yapılmaması gerektiğini özetle.", "Q40"),
        (50, "Conclusion, Future Work & Live Code Defense Handoff", "Summary of scientific takeaways and transition to Students 2 & 3 code walk.", "Future: domain adaptation, calibration split, road volume features", "reports/final/REPRODUCIBILITY_GUIDE.md", "TASK-24", "Kapanış ve canlı kod savunması için Öğrenci 2 ve 3'e devir.", "Q45"),
    ]
    lines = [
        "# TASK-25 Presentation Blueprint (50 Slides — Handoff Specification)",
        "",
        "> **Scope Note:** No PowerPoint (`.pptx`) file was generated in TASK-24. Presentation duration is not assumed. All 50 slides below map directly to verified TASK-01–24 artifacts. For Slide 8 (`Python describe()`), TASK-25 should render a clean visual table image from verified CSV statistics and never mislabel plain text as an interactive screenshot.",
        "",
    ]
    for num, title, msg, claims, asset, task, tr_note, qid in slides:
        lines.extend([
            f"### Slide {num:02d} — {title}",
            f"- **Main Message:** {msg}",
            f"- **Verified Numerical Claims:** {claims}",
            f"- **Required Table/Figure Asset:** `{asset}`",
            f"- **Source Task:** `{task}`",
            f"- **Turkish Presenter Notes:** {tr_note}",
            f"- **Potential Oral Defense Question:** See `{qid}` in `ORAL_DEFENSE_QA_EN_TR.md`",
            "",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return len(slides)


def build_english_report_markdown(
    out_path: Path,
    exp_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    fig_df: pd.DataFrame,
    tbl_df: pd.DataFrame,
    iqr_df: pd.DataFrame,
    opt_trial15: dict[str, Any],
    res_df: pd.DataFrame,
) -> str:
    """Build the full 15-chapter English academic report with Front Matter, References, and Appendices."""
    md = f"""# {PROJECT_TITLE}

**Document Type:** Final Academic Project Report (English)
**Dataset Version:** `WORKING_DATASET_V1` (LOCKED)
**Evaluation Governance:** `TEST_EVALUATION_COMPLETED` · `NO_FURTHER_TUNING_ON_TEST`
**Student 1 (Data Architect & Oral Presenter):** `[Student 1 Name / ID Placeholder]`
**Student 2 (Classical & Tree-Based Model Specialist / Code Presenter 1):** `[Student 2 Name / ID Placeholder]`
**Student 3 (TabNet & Comparative Analytics Specialist / Code Presenter 2):** `[Student 3 Name / ID Placeholder]`
**Instructor / Institution / Term:** `[Instructor Name Placeholder]` · `[Department / University Placeholder]` · `[Academic Term Placeholder]`

---

## Abstract

This study presents a leakage-controlled, end-to-end tabular machine learning investigation of traffic-flow impact severity (`Severity` 1–4) using the US Accidents dataset (`7,728,394` raw records, `46` columns; deterministic chronological working sample of `250,000` records split into `150,000` TRAIN `2016–2020`, `50,000` VALIDATION `2020–2021`, and `50,000` locked TEST `2022–2023`). We systematically evaluate timestamp-guarded weather preprocessing, baseline (`B0` Median/Mode) versus advanced (`A1` IterativeImputer with BayesianRidge) missing value imputation, mixed-type synthetic data generation (`SMOTENC` versus `CTGAN` with bounded checkpoint sampling recovery), class-imbalance strategies, and three model families: an incremental One-vs-Rest `Perceptron`, an Optuna-tuned `LightGBM` gradient boosted decision tree (`30` trials, `400` iterations / `1,600` trees), and a deep tabular `TabNet` architecture (`n_d=16, n_a=16, n_steps=3`, sparsemax attention).

On the locked 2022–2023 TEST set (`n=50,000`), among the three pre-registered CV-selected primary models, `LightGBM (ROS+w0.25)` achieved the highest Macro F1 (`0.268774`, Balanced Accuracy `0.3712`, Macro OvR ROC-AUC `0.6189`), outperforming `TabNet (ROS+w0.25)` (`0.256532`, ROC-AUC `0.5871`) and `Perceptron (ROS)` (`0.176448`, ROC-AUC `0.5035`), with both row-stratified and calendar-week block bootstraps (`1,000` replicates) strictly positive. Across all 10 registered candidates, unweighted `LightGBM + ROS` achieved the highest observed Macro F1 (`0.278932`), while real-only `No-Weather LightGBM` (`0.273161`) edged 35-feature real-only `LightGBM` (`0.269112`). Post-evaluation error analysis revealed sharp temporal label shift (`TRAIN->TEST TVD = 0.2537`), a major Source feed mix shift (`Source1`: `27.46% -> 88.12%`), absence of Severity 1 and 3 records in `2023-01..03`, and Severity 1 ranking collapse (`VAL->TEST ROC-AUC`: LightGBM `0.708 -> 0.433`, TabNet `0.769 -> 0.495`). VALIDATION explainability confirmed that Geography accounts for `46.45%` of LightGBM gain (`Start_Lng 16.43%`, `Start_Lat 15.25%`, `State 13.39%`, `Timezone 1.38%`) and the largest grouped permutation drop (`+0.0610`), whereas TabNet selects only `2.6–3.7` active features per step (`89.5%–92.5%` sparsity). Due to low minority recall, uncalibrated probabilities, and severe temporal drift, the system is explicitly classified as **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** and suited strictly for retrospective transportation analytics and research.

**Keywords:** Imbalanced Tabular Classification, Traffic-Impact Severity, Missing Value Imputation, SMOTENC, CTGAN, LightGBM, TabNet Attention Masks, TreeSHAP, Temporal Distribution Shift.

---

## Abbreviations

- **AP:** Average Precision · **CV:** Cross-Validation · **ECE:** Expected Calibration Error · **GBDT:** Gradient Boosted Decision Trees · **IQR:** Interquartile Range · **JSD:** Jensen-Shannon Distance (base-2) · **KS:** Kolmogorov-Smirnov · **MICE:** Multivariate Imputation by Chained Equations · **MVI:** Missing Value Imputation · **OHE:** One-Hot Encoding · **OOF:** Out-of-Fold · **OvR:** One-vs-Rest · **PR-AUC:** Precision-Recall Area Under Curve · **ROS:** Random Oversampling · **SHAP:** SHapley Additive exPlanations · **SMOTENC:** Synthetic Minority Over-sampling Technique for Nominal and Continuous · **TSTR / TRTR:** Train on Synthetic / Real, Test on Real · **TVD:** Total Variation Distance.

---

## Table of Contents

1. Chapter 1 — Introduction
2. Chapter 2 — Dataset Description
3. Chapter 3 — Data Quality and Exploratory Data Analysis
4. Chapter 4 — Sampling, Temporal Split and Leakage Prevention
5. Chapter 5 — Missing Value Analysis and Imputation
6. Chapter 6 — Feature Engineering and Reproducible Pipeline
7. Chapter 7 — Synthetic Data Generation (SMOTENC & CTGAN)
8. Chapter 8 — Synthetic Fidelity, Structure and Utility
9. Chapter 9 — Model Engineering (Perceptron, LightGBM & TabNet)
10. Chapter 10 — Class Imbalance and Decision Policy Optimization
11. Chapter 11 — Final Experimental Results on Locked TEST
12. Chapter 12 — Error Analysis and Temporal Distribution Shift
13. Chapter 13 — Feature Importance, TreeSHAP & TabNet Attention Masks
14. Chapter 14 — Discussion, Business Implications and Limitations
15. Chapter 15 — Conclusion and Future Work
16. Verified References & Appendices (A–J)

---

## Chapter 1 — Introduction

Traffic incidents impose substantial congestion and economic disruption across highway networks. Predicting the **traffic-flow impact severity** (`Severity` 1 = lowest delay impact to `Severity` 4 = highest delay impact) of an already-occurred incident from pre-incident environmental, spatial, roadway, and temporal attributes is a challenging, severely imbalanced multiclass tabular learning problem. Crucially, `Severity` in the US Accidents dataset represents **traffic impact**, NOT medical injury, fatality, or crash occurrence probability.

**Research Questions:** (RQ1) Does advanced MICE imputation (`A1`) improve downstream classification over Median/Mode (`B0`)? (RQ2) How do mixed-type `SMOTENC` and deep `CTGAN` compare in statistical fidelity, structural preservation, and classification utility against simple `ROS`? (RQ3) How do linear `Perceptron`, Optuna-tuned `LightGBM`, and sparse-attention `TabNet` generalize across chronological 2016–2023 shifts? (RQ4) Which features drive predictions across architectures, and why do minority classes fail under temporal shift?

---

## Chapter 2 — Dataset Description

The source dataset is **US Accidents (March 2023 release)** authored by Sobhan Moosavi and collaborators (`https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents`; original collection methodology documented in Moosavi et al., 2019, `arXiv:1906.05409`). Incidents are aggregated from streaming traffic APIs (transport agencies, law enforcement, cameras, and sensors) spanning `2016-01-14` to `2023-03-31`. The local raw CSV (`US_Accidents_March23.csv`) contains **`7,728,394` records × `46` columns** (`3,058,183,727` bytes / `2.85 GiB`, local SHA-256 verified; publisher checksum and primary Kaggle license text remain unauthenticated secondary metadata).

To support reproducible CPU-bounded multi-architecture experimentation, `WORKING_DATASET_V1` locks a deterministic `250,000`-row chronological working sample (`150,000` TRAIN, `50,000` VALIDATION, `50,000` TEST). After removing 17 IDs, post-incident leakage fields (`End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`), free-text strings, constant `Country`, and diagnostic-only `Source`, `29` leak-free base features remain (`9` numerical, `8` nominal, `12` Boolean), expanded by `6` deterministic cyclical temporal features to `35` primary predictors.

---

## Chapter 3 — Data Quality and Exploratory Data Analysis

Full structural audits (TASK-03, TASK-05, TASK-07) examined class imbalance (`TRAIN`: Severity 1 = `631` [0.42%], Severity 2 = `101,671` [67.78%], Severity 3 = `43,082` [28.72%], Severity 4 = `4,616` [3.08%]), exact/potential repeated incidents (flagged as *potential* rather than confirmed duplicates), zero-variance columns (`Country`), validity constraints, and IQR outlier fences (`IQR = Q3 - Q1`; fences `Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`).

### Table 3.1 — TRAIN Numerical IQR Outlier Summary (`reports/tables/train_iqr_summary.csv`)

{_df_to_md(iqr_df, max_rows=12)}

**Outlier Preservation Rationale:** Extreme meteorological readings (storms, low visibility, high precipitation) represent legitimate real-world conditions associated with elevated traffic impact. Deleting IQR-flagged records would distort tail distributions and minority Severity 4 support. Both `Visibility(mi)` and `Precipitation(in)` exhibit `IQR = 0`, where `1.5*IQR` flags every non-median observation. The single unverified extreme observation (`raw_row_index=2638812`, `Wind_Speed = 703.1 mph`) was preserved in real TRAIN (leaving frozen preprocessing untouched) but excluded from synthetic generator donor pools.

---

## Chapter 4 — Sampling, Temporal Split and Leakage Prevention

Equal-probability simple random sampling without replacement (`NumPy PCG64`, seed `42`, ordered `raw_row_index` eligibility pools) constructed three strictly disjoint chronological partitions:
- **TRAIN:** `2016-01-01` to `2020-05-01` (`150,000` rows; Severity `{{1: 631, 2: 101671, 3: 43082, 4: 4616}}`)
- **VALIDATION:** `2020-05-01` to `2022-01-01` (`50,000` rows; Severity `{{1: 294, 2: 43071, 3: 5550, 4: 1085}}`)
- **TEST:** `2022-01-01` to `2023-04-01` (`50,000` rows; Severity `{{1: 944, 2: 45843, 3: 1991, 4: 1222}}`)

Within TRAIN, three expanding temporal CV folds (`60k->30k`, `90k->30k`, `120k->30k`) were locked with fold-local preprocessing and fold-local synthetic generation. A strict **timestamp-guarded weather policy** masked all 9 weather features whenever `Weather_Timestamp > Start_Time` or timestamp was unknown (`566,379` newly masked cells in TRAIN, `217,679` in VALIDATION, `217,499` in TEST), complemented by an independent `C0_NO_WEATHER` control pipeline. Even `Weather_Timestamp <= Start_Time` does not prove real-time publication availability at dispatch time.

---

## Chapter 5 — Missing Value Analysis and Imputation

Natural missingness, invalid-to-missing coercions (`0` in guarded splits), and timestamp masking were tracked separately from systematic academic missingness injection (`124,546` artificial cells injected into TRAIN in TASK-08).
- **29-Base-Feature View:** `237,954` natural + `124,546` injected = `362,500 / 7,250,000` = **`5.0000%`**.
- **35-Engineered-Feature View:** `362,500 / 8,750,000` = **`4.1429%`** (`75,000`-cell shortfall when 6 zero-missingness cyclical features enter the denominator).

Accordingly, the instructor's `>=5%` missingness constraint is honestly reported as **`CONDITIONAL`** (satisfied on the 29-feature pre-engineering schema; timestamp masking is excluded from the academic bound). Controlled reconstruction benchmarks (TASK-10) compared baseline **B0 (Median/Mode)** against **A1 (`IterativeImputer` with `BayesianRidge`)** across R1 MCAR-style, R2 MAR-style, and R3 Weather-block masks. While `A1` achieved lower numerical reconstruction error (`NMAE`/`NRMSE`), it emitted `max_iter=10` convergence warnings on full-TRAIN and did not consistently improve downstream classification over `B0`, demonstrating that imputation reconstruction accuracy does not automatically translate into downstream classification gain.

---

## Chapter 6 — Feature Engineering and Reproducible Pipeline

`UnifiedPreprocessor` (`src/unified_preprocessing.py`) enforces fit-on-TRAIN-only provenance and produces three deterministic model representations from the `35` primary features (`29 base + 6 cyclical Hour/DayOfWeek/Month Sin/Cos`):
- **`P1_PERCEPTRON` (`182` CSR columns):** `155` OHE nominal + `12` binary Boolean + `9` `ROBUST_FALLBACK`-scaled numerical + `6` unscaled cyclical.
- **`P2_LIGHTGBM` (`182` CSR primary / `81` CSR `C0_NO_WEATHER`):** Original-unit numerical values (no scaling) + OHE + Boolean + cyclical.
- **`P3_TABNET` (`35` dense float32 features):** `ROBUST_FALLBACK`-scaled numerical + integer nominal category IDs (`0` reserved for unknown) + binary Boolean + unscaled cyclical.

---

## Chapter 7 — Synthetic Data Generation (SMOTENC & CTGAN)

Two distinct mixed-type generators were trained strictly on eligible real TRAIN/fold-TRAIN donors (excluding `raw_row_index=2638812`) to generate matched minority-only augmentation budgets:
- **FULL_TRAIN:** `2,524` Severity 1 + `9,232` Severity 4 = **`11,756` synthetic** -> **`161,756` augmented TRAIN**.
- **Fold-local budgets:** `FOLD_1 = 4,160` (`100` Sev1, `4,060` Sev4), `FOLD_2 = 5,806` (`120` Sev1, `5,686` Sev4), `FOLD_3 = 7,716` (`128` Sev1, `7,588` Sev4).

**SMOTENC** (`k_neighbors=5`, seed `42`) fulfilled all budgets directly. **CTGAN** (`embedding_dim=128`, `128x128` G/D, `50` epochs, CPU `30,000`-row fit cap) completed training cleanly across all four scopes but encountered a `909`-row Severity 1 shortfall under the original `50x` candidate cap (`TASK-14 PARTIAL`). Without any GAN retraining, label overwriting, or SMOTENC fallback, **TASK-14A** (`SYN-CTGAN-V1-SAMPLING-EXTENSION`, seed `43`) loaded the exact SHA-256 verified checkpoints and completed all `909` valid Severity 1 records via bounded conditional rejection sampling.

---

## Chapter 8 — Synthetic Fidelity, Structure and Utility

In TASK-15 (Full-TRAIN class-macro fidelity on common eligible real references), **SMOTENC substantially outperformed CTGAN Extended** across all four statistical criteria:
- **KS Statistic:** SMOTENC `0.02893` vs. CTGAN Extended `0.51419`
- **Normalized Wasserstein:** SMOTENC `0.04136` vs. CTGAN Extended `0.25982`
- **Categorical TVD:** SMOTENC `0.04206` vs. CTGAN Extended `0.10048`
- **Mean |Correlation Difference|:** SMOTENC `0.02681` vs. CTGAN Extended `0.09315`

In TASK-16 fixed-LightGBM utility evaluation (`8,000`-row 4-class utility pools, `2,524`-row balanced comparison, and full augmented training on VALIDATION), `Real + SMOTENC` (`0.312788`) and `ROS` (`0.310250`) modestly improved over `Real-only` (`0.304781`), whereas `Real + CTGAN` (`0.301158`) slightly declined. Primary TSTR used frozen real-TRAIN preprocessing (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`), with synthetic-only preprocessing reported separately.

---

## Chapter 9 — Model Engineering (Perceptron, LightGBM & TabNet)

1. **Perceptron (TASK-17):** Incremental OvR `partial_fit` over `12` configurations × `5` epoch checkpoints (`60` candidates) on 3 temporal folds selected `ROBUST_FALLBACK`, `eta0=0.01`, `penalty='l2'`, `alpha=0.0001`, `20` epochs. CV winner was `P17-06_ROS` (mean CV Macro F1 `0.295338`).
2. **LightGBM (TASK-18):** Sequential `30`-trial Optuna TPE search on 3 temporal folds selected **Trial #15** (`n_estimators={int(opt_trial15['n_estimators'])}` / `{int(opt_trial15['n_estimators'])*4}` trees, `learning_rate={opt_trial15['learning_rate']:.4f}`, `max_depth={int(opt_trial15['max_depth'])}`, `num_leaves={int(opt_trial15['num_leaves'])}`, `min_child_samples={int(opt_trial15['min_child_samples'])}`, `subsample={opt_trial15['subsample']}`, `colsample_bytree={opt_trial15['colsample_bytree']}`), improving real-only CV Macro F1 from `0.348129` (Trial #0 baseline) to `0.366768`.
3. **TabNet (TASK-19):** Controlled 2-architecture comparison (`T19-A_COMPACT` `8,568` params vs. `T19-B_MEDIUM` `n_d=16, n_a=16, n_steps=3`, `15` epochs, `25,664` fold / `25,684` full-TRAIN params, sparsemax, `weights=0` with explicit `CrossEntropyLoss` weighting) selected `T19-B_MEDIUM`. This controlled comparison is not claimed as exhaustive neural HPO.

---

## Chapter 10 — Class Imbalance and Decision Policy Optimization

TASK-20 trained four weighted-augmentation combinations (`I20-L01/L02/T01/T02`, post-augmentation `gamma=0.25`) and evaluated `540` OOF class-multiplier policies (`18` candidates × `30` policies) under strict minority false-positive guardrails (per-fold Severity 1 `FPR <= 0.01`, pooled precision `>= 2x` prevalence, no fold Macro F1 drop `> 0.02`). Only `15` non-identity policies passed; all CV-selected family winners fell back to `P_IDENTITY` (`NO_ACCEPTABLE_POLICY_GAIN`), locking exactly `10` candidates in `configs/final_test_candidate_registry.json`.

---

## Chapter 11 — Final Experimental Results on Locked TEST

All `10` locked candidates were evaluated once on `50,000` unseen 2022–2023 TEST records (`Severity {{1: 944, 2: 45843, 3: 1991, 4: 1222}}`) with all prediction Parquets SHA-256 locked *prior* to reading TEST labels.

### Table 11.1 — Authoritative Final Locked TEST Performance (`reports/tables/final_test_model_metrics.csv`)

{_df_to_md(exp_df[['candidate_id', 'model_family', 'selection_basis', 'mean_cv_macro_f1', 'val_macro_f1', 'test_macro_f1', 'test_balanced_accuracy', 'test_macro_roc_auc', 'test_macro_ap', 'test_sev1_recall', 'test_sev4_f1']], max_rows=12)}

- **Primary CV-Selected Winner:** `PRIM_LGBM_I20-L02_LGBM_ROS_W025` (`Macro F1 = 0.268774`, `Balanced Accuracy = 0.3712`, `Macro ROC-AUC = 0.6189`) significantly outperformed `PRIM_TABN` (`0.256532`) and `PRIM_PERC` (`0.176448`) under both row-stratified and calendar-week block bootstraps (`1,000` replicates, 95% CIs strictly `> 0`).
- **Best Observed Registered Candidate:** `SEC_DEV_L18_08_ROS` (`0.278932`, unweighted LightGBM + ROS, `+0.0098` over Real B0 LightGBM).
- **Best Real-Only Candidate:** `REF_L18_10_NO_WEATHER` (`0.273161`), edging 35-feature `REF_L18_01_REAL_B0` (`0.269112`) by `+0.0040` (block-bootstrap 95% CI straddles zero).
- **Dummy Baseline Clarification:** Majority Dummy achieved `91.69%` Accuracy solely because Severity 2 comprised `91.69%` of TEST; its Balanced Accuracy is `0.2500`, Macro AP is `0.2500`, and trapezoidal PR-AUC (`0.6250`) is a verified constant-score endpoint artifact (Erratum #8).

---

## Chapter 12 — Error Analysis and Temporal Distribution Shift

Post-evaluation diagnostics (TASK-22, read-only, zero new inference) revealed:
- **OBSERVED:** Sharp `TRAIN -> TEST` label shift (`TVD = 0.2537`, `JSD_base2 = 0.3050`; Severity 2 `67.8% -> 91.7%`, Severity 3 `28.7% -> 4.0%`, Severity 1 `0.42% -> 1.89%`); complete absence of Severity 1 and 3 in `2023-01`, `2023-02`, and `2023-03`; major Source mix shift (`Source1`: `27.46% -> 88.12%`, `Source2`: `70.92% -> 11.06%`); Severity 1 OvR ROC-AUC collapse from VALIDATION to TEST (LightGBM `0.708 -> 0.433`, TabNet `0.769 -> 0.495`); and `9,162` (`18.32%`) all-three-incorrect records (including `98.4%` of Severity 1 and `50.6%` of Severity 4).
- **PLAUSIBLE_EXPLANATION:** Non-stationary incident reporting across changing traffic API feeds (`Source1/2/3`) and regional/temporal traffic-impact shifts from 2016 to 2023.
- **NOT_ESTABLISHED:** Direct causal attribution to feed labeling policy changes (external provider specifications are unaudited) or causal harm from weather features.

---

## Chapter 13 — Feature Importance, TreeSHAP & TabNet Attention Masks

VALIDATION-only explainability (TASK-23, zero new TEST inference) reconciled frozen feature lineage (`182 -> 35 -> 32` semantic groups):
- **LightGBM Native Gain:** Geography accounts for **`46.45%`** (`Start_Lng 16.43%` + `Start_Lat 15.25%` + `State 13.39%` = `45.07%`, plus `Timezone 1.38%` = `46.45%`).
- **TabNet 3-Step Sparsemax Masks (Uniform `n=1,000`):** High sparsity across all steps — Step 0 `91.7%` (`2.9` active; `State`, `No_Exit`), Step 1 `92.5%` (`2.6` active; `Month_Sin`, `Junction`), Step 2 `89.5%` (`3.7` active; `Start_Lat`, `Timezone`).
- **Common Grouped & Bundle Permutation (`n=10,000`, 3 shared repeats):** Permuting **Geography** caused the largest Macro F1 drop across all three families (`LightGBM +0.0610`, `TabNet +0.0276`, `Perceptron +0.0280`), whereas permuting all 9 **Weather** features had negligible/mixed effect (`LightGBM +0.0027`, `TabNet -0.0049`, `Perceptron +0.0093`). Cross-model permutation agreement (`Perm_LGBM` vs `Perm_TabNet`) reached Spearman `rho = 0.5785` (`6/10` Top-10 overlap).
- **Native LightGBM TreeSHAP (`n=512`):** Exact raw-margin additivity verified (`max_dev <= 3.20e-14`); signed-first grouped contributions show `Month` and `Start_Lat` dominating Severity 1 margins and `State` and `Hour` dominating Severity 4 margins. Explainability diagnostics are non-causal.

---

## Chapter 14 — Discussion, Business Implications and Limitations

Synthesizing all four research questions: (1) advanced MVI improved weather reconstruction but not consistently downstream classification due to weather's modest incremental signal; (2) SMOTENC beat CTGAN in statistical fidelity, while simple ROS matched or exceeded synthetic augmentation for LightGBM and SMOTENC helped TabNet (`+0.0216`); (3) LightGBM consistently led on locked TEST, with TabNet in between and Perceptron weakest; and (4) severe temporal/source drift degraded Severity 1 ranking below chance on 2022–2023 TEST.

**Business Implications & Deployment Readiness:** Findings are valuable for **retrospective transportation analytics, traffic-impact research, and benchmark methodology**. Because of low Macro F1 (`0.2688–0.2789`), Severity 1 failure, uncalibrated probabilities, weather-timestamp publication uncertainty, and non-stationary temporal drift, the models are explicitly **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** and must never be used for emergency dispatch or injury/fatality prediction.

---

## Chapter 15 — Conclusion and Future Work

This study delivered a rigorously audited, leakage-free comparison of imputation, synthetic generation, linear/tree/deep tabular classifiers, error/drift diagnostics, and explainability on 250,000 US traffic accident records. Future work (not executed on locked TEST) should explore source-aware domain adaptation, dedicated chronological probability calibration, richer roadway/traffic-volume features (speed limits, lane counts, live congestion), and rolling temporal retraining schedules.

---

## Verified References

1. Moosavi, S., Samavatian, M. H., Parthasarathy, S., & Ramnath, R. (2019). *A Countrywide Traffic Accident Dataset*. arXiv:1906.05409. (Verified external primary source).
2. Moosavi, S. *US Accidents (2016–2023)*. Kaggle (`https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents`). (User-designated source; local March 2023 CSV verified).
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
4. Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). *Modeling Tabular data using Conditional GAN (CTGAN)*. NeurIPS 2019.
5. Ke, G., Meng, Q., Finley, T., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
6. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD 2019.
7. Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021.
8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS 2017.
9. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.

---

## Appendices (Consolidated Index)

- **Appendix A (Compliance Audit):** Full 18-requirement audit in `reports/final/ACADEMIC_COMPLIANCE_MATRIX.csv` (`PASS: {int((comp_df['compliance_status']=='PASS').sum())}`, `CONDITIONAL: {int((comp_df['compliance_status']=='CONDITIONAL').sum())}`, `PENDING_ORAL_DEFENSE: {int((comp_df['compliance_status']=='PENDING_ORAL_DEFENSE').sum())}`).
- **Appendix B (Experiment & Evidence Registries):** `reports/final/FINAL_EXPERIMENT_REGISTRY.csv` and `reports/final/FINAL_EVIDENCE_REGISTRY.csv`.
- **Appendix C (Figure & Table Indexes):** `reports/final/FINAL_FIGURE_INDEX.csv` ({len(fig_df)} curated figures, all 6 mandatory plots verified) and `reports/final/FINAL_TABLE_INDEX.csv` ({len(tbl_df)} curated tables).
- **Appendix D (Resource Audit & Errata):** `reports/final/FINAL_RESOURCE_USAGE.csv` and `reports/final/VERIFIED_ERRATA.md`.
- **Appendix E (Reproducibility, Oral Defense & TASK-25 Handoff):** `REPRODUCIBILITY_GUIDE.md`, `ORAL_DEFENSE_QA_EN_TR.md` (45 EN/TR Q&A), and `TASK25_PRESENTATION_BLUEPRINT.md` (50 slides).
"""
    out_path.write_text(md, encoding="utf-8")
    return md


def build_turkish_executive_report(out_path: Path, exp_df: pd.DataFrame, comp_df: pd.DataFrame) -> None:
    """Write a comprehensive standalone Turkish academic report covering all 15 chapters."""
    md = f"""# ABD Trafik Kazası Şiddet Tahmini: Eksik Veri Doldurma, Sentetik Veri Üretimi, Makine Öğrenmesi ve Zamansal Genelleme Üzerine Karşılaştırmalı Bir Çalışma

**Belge Türü:** Nihai Akademik Proje Raporu (Türkçe Tam Özet Rapor)
**Veri Seti Sürümü:** `WORKING_DATASET_V1` (KİLİTLİ)
**Değerlendirme Yönetişimi:** `TEST_EVALUATION_COMPLETED` · `NO_FURTHER_TUNING_ON_TEST`
**Öğrenci / Ekip / Danışman Bilgileri:** `[Öğrenci 1 / 2 / 3 Ad-Soyad ve Numara Yer Tutucu]` · `[Öğretim Üyesi / Kurum Yer Tutucu]`

---

## Özet

Bu çalışma, **US Accidents (Mart 2023)** veri seti (`7.728.394` ham kayıt × `46` sütun) üzerinden deterministik kronolojik örnekleme ile oluşturulan `250.000` kayıtlık (`150.000` TRAIN `2016–2020`, `50.000` VALIDATION `2020–2021`, `50.000` kilitli TEST `2022–2023`) dengesiz çok-sınıflı tablo verisinde **trafik akışı etkisi şiddetini** (`Severity` 1–4) tahmin etmek için uçtan uca, sızıntısız bir makine öğrenmesi karşılaştırması sunmaktadır. `Severity` bu veri setinde tıbbi yaralanma veya ölüm değil, gerçekleşmiş bir kazanın **trafik akışı üzerindeki gecikme etkisini** ifade eder.

Çalışmada zaman-damgası korumalı hava verisi maskelemesi (`Weather_Timestamp <= Start_Time`), temel (`B0` Medyan/Mod) ve ileri (`A1` `IterativeImputer` BayesianRidge) eksik veri doldurma, iki farklı sentetik veri üretim yöntemi (`SMOTENC` ve `CTGAN` + TASK-14A checkpoint kurtarma), sınıf dengesizliği politikaları (`540` OOF değerlendirme) ve üç model ailesi (**Perceptron**, Optuna ile ayarlanmış **LightGBM** ve derin seyrek-dikkatli **TabNet**) sistematik olarak karşılaştırılmıştır.

Kilitli 2022–2023 TEST setinde (`n=50.000`), önceden CV ile seçilen üç birincil aday arasında **LightGBM (ROS+w0.25)** en yüksek Macro F1 (`0.268774`, Balanced Accuracy `0.3712`, Macro OvR ROC-AUC `0.6189`) skoruna ulaşarak **TabNet (ROS+w0.25)** (`0.256532`, ROC-AUC `0.5871`) ve **Perceptron (ROS)** (`0.176448`, ROC-AUC `0.5035`) modellerini hem satır-bazlı hem takvim-haftası blok bootstrap (%95 güven aralıkları sıfırın kesinlikle üzerinde) testlerinde geçmiştir. Tüm 10 kayıtlı aday arasında en yüksek gözlenen skor ağırlıksız **LightGBM + ROS** (`0.278932`), en yüksek yalnızca-gerçek (real-only) skor ise **No-Weather LightGBM** (`0.273161`) olmuştur.

---

## 1. Veri Seti, Kalite Denetimi ve Zamansal Bölme (Bölüm 1–4)

- **Ham vs. Çalışma Verisi:** `7.728.394` ham kayıttan (`2.85 GiB`) her zaman diliminde yerine koymadan eşit olasılıklı (`PCG64`, seed `42`) örnekleme ile `250.000` satır kilitlendi; kimlik, kaza sonrası sızıntı (`End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`) ve serbest metin içeren 17 sütun çıkarılarak `29` temel + `6` döngüsel zaman = `35` birincil öznitelik oluşturuldu.
- **Aykırı Değer (IQR) Politikası:** Aşırı hava koşulları gerçek trafik olayları olduğundan IQR işaretli kayıtlar silinmedi; `Visibility` ve `Precipitation` için `IQR = 0` durumu `ROBUST_FALLBACK` (StandardScaler geçişi) ile çözüldü. Doğrulanmamış `703.1 mph` rüzgar kaydı (`raw_row_index=2638812`) gerçek TRAIN'de korunup yalnızca sentetik donör havuzundan çıkarıldı.
- **Zamansal Bölme ve Sızıntı Önleme:** Rastgele bölme gelecek sızıntısına yol açacağından kronolojik bölme ve 3 genişleyen zamansal CV fold'u (`60k/90k/120k -> 30k`) kullanıldı. Kaza sonrası kaydedilen veya zaman damgası bilinmeyen 9 hava özniteliği maskelendi (`TRAIN=566.379`, `VAL=217.679`, `TEST=217.499` hücre).

## 2. Eksik Veri, Ön-İşleme ve Sentetik Üretim (Bölüm 5–8)

- **%5 Eksik Veri Kriteri (`CONDITIONAL`):** Doğal eksiklik + `124.546` enjekte hücre = `362.500` hücre; 29 temel özellik şemasında tam **`%5.0000`** (`362.500 / 7.250.000`), 35 mühendislik sonrası şemada **`%4.1429`** (`362.500 / 8.750.000`) olduğundan koşulsuz PASS yerine `CONDITIONAL` olarak raporlandı.
- **MVI Bulgusu (`B0` vs `A1`):** `A1` (MICE BayesianRidge) sayısal yeniden yapılandırmada (NMAE/NRMSE) daha iyi olsa da sınıflandırmada `B0`'a karşı tutarlı üstünlük sağlamadı.
- **SMOTENC vs. CTGAN:** Full-TRAIN için eşleştirilmiş `11.756` sentetik kayıt (`2.524` Sev1 + `9.232` Sev4 -> `161.756`) üretildi. TASK-14 CTGAN'ın `909` Severity 1 eksiği TASK-14A'da yeniden eğitim yapılmadan dondurulmuş checkpoint örneklemesiyle tamamlandı. İstatistiksel sadakatte **SMOTENC** açık ara üstün çıktı (KS `0.0289` vs `0.5142`, CorrDelta `0.0268` vs `0.0932`). Ancak sentetik veri tüm modellerde otomatik kazanç üretmedi: TEST'te TabNet+SMOTENC gerçek TabNet'e göre `+0.0216` kazandırırken, LightGBM'de basit ROS (`0.2789`) sentetik yöntemleri geçti.

## 3. Model Mühendisliği ve Kilitli TEST Sonuçları (Bölüm 9–11)

{_df_to_md(exp_df[['candidate_id', 'model_family', 'selection_basis', 'val_macro_f1', 'test_macro_f1', 'test_balanced_accuracy', 'test_macro_roc_auc', 'test_sev1_recall', 'test_sev4_f1']], max_rows=12)}

- **Majority Dummy Uyarısı:** TEST'te Severity 2 oranı `%91.69` olduğu için Dummy `%91.69` Accuracy alsa da Balanced Accuracy `0.2500`'dır; Dummy trapezoidal PR-AUC `0.6250` ise sabit skor uç-nokta geometrisinin ürettiği bir artefakttır (`AP = 0.2500`, Erratum #8).

## 4. Hata Analizi, Zamansal Kayma ve Açıklanabilirlik (Bölüm 12–13)

- **Zamansal ve Kaynak Kayması:** `TRAIN -> TEST` etiket TVD = `0.2537` (Severity 2 `%67.8 -> %91.7`, Severity 3 `%28.7 -> %4.0`), `Source1` payı `%27.46 -> %88.12`, ve `2023-01..03` aylarında Severity 1 ve 3 tamamen yok. Severity 1 OvR ROC-AUC VALIDATION'dan TEST'e geçerken LightGBM'de `0.708 -> 0.433`, TabNet'te `0.769 -> 0.495`'e çöktü. Üç birincil model `9.162` (%18.32) kayıtta ortak hata yapıyor.
- **Modeller Neye Bakıyor (VALIDATION Açıklanabilirliği):** LightGBM kazancının **`%46.45`**'i coğrafyadan (`Start_Lng %16.43`, `Start_Lat %15.25`, `State %13.39`, `Timezone %1.38`) geliyor ve Coğrafya paketi permütasyonu en büyük Macro F1 düşüşünü üretiyor (`LGBM +0.0610`, `TabNet +0.0276`, `Perceptron +0.0280`), oysa 9 hava özelliğinin tamamının permütasyon etkisi çok sınırlı (`LGBM +0.0027`, `TabNet -0.0049`). TabNet sparsemax maskeleri adım başına özelliklerin `%89.5–92.5`'ini sıfırlayarak yalnızca `2.6–3.7` aktif özellik seçiyor. TreeSHAP toplanabilirliği `<= 3.20e-14` ile doğrulandı.

## 5. İş Sonuçları, Kısıtlar ve Akademik Uyum (Bölüm 14–15)

- **Akademik Uyum:** `18` yönerge maddesinin `{int((comp_df['compliance_status']=='PASS').sum())}` tanesi `PASS`, `{int((comp_df['compliance_status']=='CONDITIONAL').sum())}` tanesi `CONDITIONAL` (%5 eksik veri 29-vs-35 payda ayrımı), `{int((comp_df['compliance_status']=='PENDING_ORAL_DEFENSE').sum())}` tanesi `PENDING_ORAL_DEFENSE` durumundadır.
- **Operasyonel Dağıtım Kararı:** Düşük Macro F1, Severity 1 sıralama çöküşü, kalibre edilmemiş olasılıklar ve ağır zamansal kayma nedeniyle sistem **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** durumundadır; yalnızca geriye dönük trafik-etkisi analitiği ve akademik araştırma için uygundur.
"""
    out_path.write_text(md, encoding="utf-8")


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Page ")
    run.font.size = Pt(9)
    fld1 = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld1)
    run2 = p.add_run(" of ")
    run2.font.size = Pt(9)
    fld2 = parse_xml(r'<w:fldSimple %s w:instr="NUMPAGES"/>' % nsdecls("w"))
    p._p.append(fld2)


def _add_toc_field(doc: Document) -> None:
    p = doc.add_paragraph()
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, instr, fld_sep, fld_end])
    note = doc.add_paragraph("Right-click and select 'Update Field' in Microsoft Word to populate dynamic page numbers.")
    note.runs[0].italic = True
    note.runs[0].font.size = Pt(8.5)


def _add_styled_table(doc: Document, df: pd.DataFrame, max_rows: int = 15, col_font_pt: float = 7.5) -> None:
    sub = df.head(max_rows)
    tbl = doc.add_table(rows=1 + len(sub), cols=len(sub.columns))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for j, col in enumerate(sub.columns):
        hdr[j].text = str(col)
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>')
        hdr[j]._tc.get_or_add_tcPr().append(shading)
        for p in hdr[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(col_font_pt)
                r.font.color.rgb = RGBColor(255, 255, 255)
    for i, (_, row) in enumerate(sub.iterrows(), start=1):
        cells = tbl.rows[i].cells
        for j, col in enumerate(sub.columns):
            val = row[col]
            cells[j].text = f"{val:.4f}" if isinstance(val, float) else str(val)
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(col_font_pt)


def build_english_report_docx(
    out_path: Path,
    root: Path,
    exp_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    fig_df: pd.DataFrame,
    iqr_df: pd.DataFrame,
    opt_trial15: dict[str, Any],
) -> None:
    """Build a publication-grade formatted Word DOCX with TOC, page numbers, styled tables, and embedded 300-DPI figures."""
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.90)
        sec.right_margin = Inches(0.90)
        _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    # Title Page
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run(PROJECT_TITLE)
    r.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor(31, 78, 121)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("\nFinal Academic Project Report (English)\nDataset Version: WORKING_DATASET_V1 (LOCKED) | TEST_EVALUATION_COMPLETED\n\n").italic = True

    meta_lines = [
        "Student 1 (Data Architect & Oral Presenter): [Student 1 Name / ID Placeholder]",
        "Student 2 (Classical & Tree-Based Model Specialist / Code Presenter 1): [Student 2 Name / ID Placeholder]",
        "Student 3 (TabNet & Comparative Analytics Specialist / Code Presenter 2): [Student 3 Name / ID Placeholder]",
        "Instructor: [Instructor Name Placeholder]",
        "Department / Institution: [Department / University Placeholder]",
        "Term / Date: [Academic Term Placeholder]",
    ]
    for ml in meta_lines:
        mp = doc.add_paragraph(ml)
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.runs[0].font.size = Pt(10)

    doc.add_page_break()

    # Abstract & TOC
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "This study presents a leakage-controlled, end-to-end tabular machine learning investigation of traffic-flow impact severity "
        "(Severity 1-4) on the US Accidents dataset (7,728,394 raw records, 46 columns; locked 250,000-row chronological working sample: "
        "150,000 TRAIN 2016-2020, 50,000 VALIDATION 2020-2021, 50,000 TEST 2022-2023). On the locked TEST set, among the three pre-registered "
        "CV-selected primary models, LightGBM (ROS+w0.25) achieved the highest Macro F1 (0.2688, Macro ROC-AUC 0.6189), followed by TabNet "
        "(ROS+w0.25, 0.2565) and Perceptron (ROS, 0.1764). Across all 10 registered candidates, unweighted LightGBM+ROS achieved the highest "
        "observed Macro F1 (0.2789), and real-only No-Weather LightGBM (0.2732) edged 35-feature Real B0 LightGBM (0.2691). Strong temporal "
        "label shift (TVD=0.2537), Source mix shift (Source1 27.5%->88.1%), and Severity 1 ranking collapse (ROC-AUC 0.708->0.433 in LightGBM) "
        "confirm that the system is NOT_READY_FOR_OPERATIONAL_DEPLOYMENT and is suited strictly for retrospective transportation research."
    )
    doc.add_heading("Table of Contents", level=1)
    _add_toc_field(doc)
    doc.add_page_break()

    def _embed_fig(fig_id: str) -> None:
        row = fig_df[fig_df["figure_id"] == fig_id].iloc[0]
        img_p = root / row["path"]
        if img_p.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.add_run().add_picture(str(img_p), width=Inches(6.2))
            cap = doc.add_paragraph(f"Figure ({fig_id}, {row['source_task']}, Scope={row['scope']}): {row['caption']}")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].italic = True
            cap.runs[0].font.size = Pt(8.5)

    # Chapters 1-15 concise structured academic prose + embedded tables & all 6 mandatory diagnostic plots
    chapters = [
        ("Chapter 1 — Introduction",
         "Predicting the traffic-flow impact severity (Severity 1 = lowest delay, Severity 4 = highest delay) of already-occurred traffic "
         "incidents is a severely imbalanced multiclass tabular learning task. Severity does NOT measure medical injury, fatality, or crash "
         "occurrence probability. This study investigates MVI (B0 vs A1), synthetic generation (SMOTENC vs CTGAN vs ROS), three model families "
         "(Perceptron, Optuna-tuned LightGBM, TabNet), temporal generalization (2016-2023), error/drift diagnostics, and explainability."),
        ("Chapter 2 — Dataset Description",
         "Source: US Accidents (March 2023 release; Moosavi et al., arXiv:1906.05409; Kaggle). Raw CSV contains 7,728,394 rows x 46 columns "
         "(2.85 GiB, SHA-256 verified). WORKING_DATASET_V1 locks 250,000 sampled rows (150k TRAIN, 50k VALIDATION, 50k TEST). After excluding "
         "17 IDs, post-incident leakage columns (End_Time, End_Lat, End_Lng, Distance), free text, constant Country, and diagnostic-only Source, "
         "29 leak-free base features + 6 cyclical temporal features form the 35 primary predictors."),
        ("Chapter 3 — Data Quality and Exploratory Data Analysis",
         "IQR = Q3 - Q1 with fences Q1 - 1.5*IQR and Q3 + 1.5*IQR. Outliers were preserved because extreme weather/traffic readings represent "
         "legitimate events tied to minority Severity 4; Visibility and Precipitation have IQR=0 and use StandardScaler fallback. Unverified "
         "Wind_Speed=703.1 mph (raw_row_index=2638812) was preserved in real TRAIN and excluded only from synthetic donor pools."),
    ]
    for h, body in chapters:
        doc.add_heading(h, level=1)
        doc.add_paragraph(body)
    _add_styled_table(doc, iqr_df.iloc[:, :8], max_rows=10)

    doc.add_heading("Chapter 4 — Sampling, Temporal Split and Leakage Prevention", level=1)
    doc.add_paragraph(
        "Chronological partitions (TRAIN 2016-2020: 150k; VALIDATION 2020-2021: 50k; TEST 2022-2023: 50k) with zero row overlap prevent "
        "future leakage. Three expanding temporal CV folds (60k/90k/120k -> 30k) isolate preprocessing and synthetic generation. All 9 weather "
        "features are masked whenever Weather_Timestamp > Start_Time or unknown, paired with an independent No-Weather control."
    )
    _embed_fig("FIG-02")

    doc.add_heading("Chapter 5 — Missing Value Analysis and Imputation", level=1)
    doc.add_paragraph(
        "Natural + 124,546 injected missing cells = 362,500 cells, yielding 5.0000% on the 29-feature base schema (7,250,000 cells) and "
        "4.1429% on the 35-feature post-engineering schema (8,750,000 cells) -> CONDITIONAL compliance (timestamp masking excluded). "
        "Advanced MICE (A1 IterativeImputer BayesianRidge) improved weather reconstruction NMAE/NRMSE over B0 (Median/Mode) but did not "
        "consistently improve downstream classification."
    )
    _embed_fig("FIG-03")
    _embed_fig("FIG-04")

    doc.add_heading("Chapter 6 — Feature Engineering and Reproducible Pipeline", level=1)
    doc.add_paragraph(
        "UnifiedPreprocessor produces 182 CSR columns for Perceptron (ROBUST_FALLBACK) and LightGBM (unscaled numeric), 81 CSR columns for "
        "C0_NO_WEATHER, and 35 dense float32 features with integer nominal category IDs (0=unknown) for TabNet."
    )

    doc.add_heading("Chapter 7 — Synthetic Data Generation (SMOTENC & CTGAN)", level=1)
    doc.add_paragraph(
        "Matched minority augmentation budgets (11,756 full-TRAIN: 2,524 Sev1 + 9,232 Sev4 -> 161,756; Fold 1/2/3 = 4,160 / 5,806 / 7,716) "
        "were generated via SMOTENC (k=5) and CTGAN (50 epochs, 30k CPU fit cap). TASK-14 CTGAN's 909-row Sev1 shortfall (PARTIAL) was "
        "resolved in TASK-14A via bounded checkpoint sampling (seed=43) with zero retraining, zero label overwrite, and zero SMOTENC fallback."
    )

    doc.add_heading("Chapter 8 — Synthetic Fidelity, Structure and Utility", level=1)
    doc.add_paragraph(
        "SMOTENC substantially outperformed CTGAN Extended in statistical fidelity (KS 0.0289 vs 0.5142; Norm-W 0.0414 vs 0.2598; "
        "Categorical TVD 0.0421 vs 0.1005; Mean |CorrDelta| 0.0268 vs 0.0932). Fixed-LightGBM VALIDATION utility showed modest gains for "
        "SMOTENC (0.3128) and ROS (0.3103) over Real-only (0.3048), while CTGAN slightly declined (0.3012)."
    )
    _embed_fig("FIG-05")
    _embed_fig("FIG-06")

    doc.add_heading("Chapter 9 — Model Engineering (Perceptron, LightGBM & TabNet)", level=1)
    doc.add_paragraph(
        f"Perceptron (12 configs x 5 epoch checkpoints) selected ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs. LightGBM (30 Optuna TPE trials) "
        f"selected Trial #15 (n_estimators={int(opt_trial15['n_estimators'])} / {int(opt_trial15['n_estimators'])*4} trees, lr={opt_trial15['learning_rate']:.4f}, "
        f"max_depth={int(opt_trial15['max_depth'])}, num_leaves={int(opt_trial15['num_leaves'])}). TabNet selected T19-B_MEDIUM "
        "(n_d=16, n_a=16, n_steps=3, 15 epochs, 25,684 full-TRAIN params, sparsemax, weights=0 with explicit CrossEntropyLoss weighting)."
    )

    doc.add_heading("Chapter 10 — Class Imbalance and Decision Policy Optimization", level=1)
    doc.add_paragraph(
        "TASK-20 evaluated 540 OOF class-multiplier policies across 18 candidates under minority false-positive protection (FPR<=0.01/fold, "
        "precision>=2x prevalence). Only 15 non-identity policies passed; all CV family winners kept P_IDENTITY, locking 10 candidates for TEST."
    )

    doc.add_heading("Chapter 11 — Final Experimental Results on Locked TEST", level=1)
    doc.add_paragraph(
        "On locked TEST (n=50,000), Primary CV-selected LightGBM (0.2688) beat TabNet (0.2565) and Perceptron (0.1764) strictly above zero "
        "on both row-stratified and calendar-week block bootstraps. Best observed registered candidate was Secondary LightGBM ROS (0.2789); "
        "best real-only candidate was No-Weather LightGBM (0.2732) vs Real B0 LightGBM (0.2691). Majority Dummy's 91.7% Accuracy reflects "
        "class imbalance, and its trapezoidal PR-AUC=0.625 is a verified constant-score endpoint artifact (AP=0.2500)."
    )
    _add_styled_table(
        doc,
        exp_df[["candidate_id", "model_family", "val_macro_f1", "test_macro_f1", "test_balanced_accuracy", "test_macro_roc_auc", "test_sev1_recall", "test_sev4_f1"]],
        max_rows=10,
        col_font_pt=7.0,
    )
    _embed_fig("FIG-09")
    _embed_fig("FIG-10")
    _embed_fig("FIG-11")

    doc.add_heading("Chapter 12 — Error Analysis and Temporal Distribution Shift", level=1)
    doc.add_paragraph(
        "OBSERVED: TRAIN->TEST label TVD=0.2537 (Sev2 67.8%->91.7%, Sev3 28.7%->4.0%), absent Sev1 & Sev3 in 2023-01..03, Source1 mix shift "
        "(27.5%->88.1%), Sev1 ROC-AUC collapse (VAL->TEST: LightGBM 0.708->0.433, TabNet 0.769->0.495), and 9,162 (18.32%) all-three-incorrect "
        "records. PLAUSIBLE_EXPLANATION: Source feed mix and non-stationary reporting. NOT_ESTABLISHED: Unaudited causal feed policy changes."
    )
    _embed_fig("FIG-13")
    _embed_fig("FIG-15")

    doc.add_heading("Chapter 13 — Feature Importance, TreeSHAP & TabNet Attention Masks", level=1)
    doc.add_paragraph(
        "On guarded VALIDATION (zero new TEST inference), LightGBM Geography gain share totals 46.45% (Start_Lng 16.43% + Start_Lat 15.25% "
        "+ State 13.39% + Timezone 1.38%), and permuting Geography drops Macro F1 by +0.0610 (LightGBM), +0.0276 (TabNet), and +0.0280 (Perceptron), "
        "whereas permuting all 9 Weather features has minimal effect (+0.0027 / -0.0049 / +0.0093). TabNet sparsemax masks achieve 89.5%-92.5% "
        "sparsity (2.6-3.7 active features/step). Native LightGBM TreeSHAP verified exact raw-margin additivity (max_dev <= 3.20e-14)."
    )
    _embed_fig("FIG-17")

    doc.add_heading("Chapter 14 — Discussion, Business Implications and Limitations", level=1)
    doc.add_paragraph(
        "This study is suitable for retrospective traffic-impact analytics and ML benchmarking. Due to low Macro F1, Severity 1 collapse under "
        "temporal drift, uncalibrated probabilities, and weather-timestamp ambiguity, deployment readiness is explicitly "
        "NOT_READY_FOR_OPERATIONAL_DEPLOYMENT. All 12 verified cross-task errata are documented transparently in VERIFIED_ERRATA.md."
    )

    doc.add_heading("Chapter 15 — Conclusion and Future Work", level=1)
    doc.add_paragraph(
        "LightGBM led on locked TEST, TabNet delivered interpretable sparse attention in between, and Perceptron lagged. Future work should "
        "investigate source-aware domain adaptation, dedicated chronological calibration, richer roadway/traffic-volume features, and rolling "
        "temporal retraining."
    )

    doc.add_heading("Academic Compliance Summary", level=1)
    _add_styled_table(doc, comp_df[["requirement_id", "category", "compliance_status", "source_task", "limitation"]], max_rows=18, col_font_pt=7.0)

    doc.add_heading("References", level=1)
    refs = [
        "1. Moosavi, S., Samavatian, M. H., Parthasarathy, S., & Ramnath, R. (2019). A Countrywide Traffic Accident Dataset. arXiv:1906.05409.",
        "2. Moosavi, S. US Accidents (2016-2023). Kaggle: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents.",
        "3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE. JAIR 16, 321-357.",
        "4. Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). Modeling Tabular data using Conditional GAN (CTGAN). NeurIPS.",
        "5. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS.",
        "6. Akiba, T., et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD.",
        "7. Arik, S. O., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. AAAI.",
        "8. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS.",
        "9. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825-2830.",
    ]
    for rf in refs:
        doc.add_paragraph(rf)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
