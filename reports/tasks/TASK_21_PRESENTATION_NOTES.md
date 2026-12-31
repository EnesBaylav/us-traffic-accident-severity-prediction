# TASK-21 Presentation Notes — Final Locked TEST Results (EN / TR)

## 1. Single-Shot Locked TEST Governance / Kilitli TEST Yönetişimi
- **EN:** All 10 candidates were locked in `configs/final_test_candidate_registry.json` prior to opening `test_raw.parquet` (`50,000` accidents from `2022-01-01` to `2023-03-31`). Frozen preprocessing and models ran once with zero refit or threshold tuning, and all predictions were checksum-locked before computing metrics.
- **TR:** 10 aday `test_raw.parquet` (`2022–2023`, 50.000 kayıt) açılmadan önce SHA-256 ile kilitlendi; yeniden eğitim, ön işleme fit veya eşik ayarı yapılmadan tek seferde değerlendirildi.

## 2. Primary Model Family Comparison / Birincil Model Ailesi Karşılaştırması
- **EN:** Among the 3 CV-selected primary candidates, `PRIM_LGBM_I20-L02_LGBM_ROS_W025 (0.268774)` led on TEST Macro F1 (`PERC=0.1764, LGBM=0.2688, TABN=0.2565`). Across all 10 registered models, `SEC_DEV_L18_08_ROS (0.278932)` achieved the highest observed TEST Macro F1, while `REF_L18_01_REAL_B0 (0.269112)` led among real-only references.
- **TR:** 3 birincil CV-seçili aday arasında `PRIM_LGBM_I20-L02_LGBM_ROS_W025 (0.268774)` önde yer aldı. Tüm 10 aday içinde gözlenen en yüksek TEST Macro F1 `SEC_DEV_L18_08_ROS (0.278932)` oldu; saf gerçek veri referanslarında `REF_L18_01_REAL_B0 (0.269112)` liderdir.

## 3. Temporal Shift & Minority Challenge / Zamansal Kayma ve Azınlık Zorluğu
- **EN:** In `2022–2023` TEST, Severity 2 dominates (`91.7%`), Severity 3 drops sharply (`4.0%` vs `28.7%` in TRAIN), and Severity 1 rises (`1.9%`). This real-world temporal drift explains the Validation-to-TEST shift and highlights why paired calendar-week block bootstrap uncertainty is essential.
- **TR:** `2022–2023` TEST döneminde Severity 2 oranı `%91.7`'ye çıkarken Severity 3 `%4.0`'a gerilemiştir. Bu gerçek zamansal dağılım kayması, geliştirme ile TEST arasındaki farkı açıklar.
