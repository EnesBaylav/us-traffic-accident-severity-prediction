# TASK-14A — CTGAN Checkpoint Sampling Recovery

## 1. Executive Summary

TASK-14A (`SYN-CTGAN-V1-SAMPLING-EXTENSION`) tamamlandı (**COMPLETE_WITH_WARNINGS — READY_FOR_TASK15**). Hiçbir CTGAN generator yeniden eğitilmeden (`Generators retrained: 0`), TASK-14'te kaydedilmiş 4 frozen checkpoint'ten yalnızca **Severity 1** için kontrollü ek örnekleme (`seed=43`, 4 CPU thread, maksimum 600s/scope) yapıldı. Toplam **909 / 909** eksik Severity 1 kaydı kurtarıldı (kalan açık: **0**). Orijinal TASK-14 `PARTIAL` raporları, checkpoint'leri ve synthetic Parquet dosyaları hiç değiştirilmeden korunmuştur.

## 2. Protocol Governance & Frozen Checkpoint Reuse

Bu çalışma orijinal 50× aday bütçesi protokolünün sonradan tanımlanan kontrollü uzantısıdır (`SYN-CTGAN-V1-SAMPLING-EXTENSION`). Orijinal TASK-14 başarısız bütçe kontrolleri geçmişe dönük PASS yapılmamıştır. Her kapsam yalnız kendi TASK-14 fitted CTGAN checkpoint'ini (`FULL_TRAIN`, `FOLD_1`, `FOLD_2`, `FOLD_3`) SHA-256 checksum doğrulamasıyla yeniden yüklemiştir. Epoch artırma, warm-start, class replication, Severity overwrite, gerçek kayıt kopyalama, SMOTENC fallback veya büyük fiziksel ihlalleri clipping ile düzeltme uygulanmamıştır.

## 3. Recovery Sampling Results & Acceptance Diagnostics

| scope | status | original_sev1_rows | recovery_target | recovery_accepted | remaining_shortfall | extended_sev1_rows | target_total_sev1 | extended_sev4_rows | extended_total_synthetic | extended_augmented_rows | prefix_replay_scope | prefix_replay_exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | COMPLETE | 1954 | 570 | 570 | 0 | 2524 | 2524 | 9232 | 11756 | 161756 | FIRST_5000_CANDIDATE_BATCH_PREFIX | True |
| FOLD_1 | COMPLETE | 4 | 96 | 96 | 0 | 100 | 100 | 4060 | 4160 | 64160 | FIRST_5000_CANDIDATE_BATCH_PREFIX | True |
| FOLD_2 | COMPLETE | 3 | 117 | 117 | 0 | 120 | 120 | 5686 | 5806 | 95806 | FIRST_5000_CANDIDATE_BATCH_PREFIX | True |
| FOLD_3 | COMPLETE | 2 | 126 | 126 | 0 | 128 | 128 | 7588 | 7716 | 127716 | FIRST_5000_CANDIDATE_BATCH_PREFIX | True |

| scope | target_class | additional_target | max_additional_candidates | generated_candidate_rows | rejected_wrong_class_rows | rejected_invalid_domain_rows | valid_candidates | accepted_final_rows | unused_valid_surplus | acceptance_rate | remaining_shortfall | sampling_batches | sampling_seconds | timed_out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 570 | 100000 | 40000 | 38973 | 442 | 585 | 570 | 15 | 0.014625 | 0 | 8 | 2.5032 | False |
| FOLD_1 | 1 | 96 | 300000 | 245000 | 244893 | 11 | 96 | 96 | 0 | 0.000392 | 0 | 49 | 22.6191 | False |
| FOLD_2 | 1 | 117 | 500000 | 435000 | 434875 | 8 | 117 | 117 | 0 | 0.000269 | 0 | 87 | 37.466 | False |
| FOLD_3 | 1 | 126 | 800000 | 335000 | 334823 | 50 | 127 | 126 | 1 | 0.000379 | 0 | 67 | 27.1453 | False |

Her kapsamda başlangıçta `seed=43` bir kez ayarlanmış (batch öncesi RNG resetlenmemiştir) ve her çağrıda en fazla 5.000 aday üretilmiştir. State-coordinate bounding box ve daylight-hour tanı bayrakları yeni reddetme kriteri yapılmamıştır.

## 4. Extended Augmentation Partitions & Class Distribution

| scope | Severity | real_count | original_ctgan_v1_synthetic | recovery_additional_synthetic | extended_ctgan_synthetic | extended_augmented_count | matched_smotenc_budget |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 631 | 1954 | 570 | 2524 | 3155 | True |
| FULL_TRAIN | 2 | 101674 | 0 | 0 | 0 | 101674 | True |
| FULL_TRAIN | 3 | 43079 | 0 | 0 | 0 | 43079 | True |
| FULL_TRAIN | 4 | 4616 | 9232 | 0 | 9232 | 13848 | True |
| FOLD_1 | 1 | 25 | 4 | 96 | 100 | 125 | True |
| FOLD_1 | 2 | 38700 | 0 | 0 | 0 | 38700 | True |
| FOLD_1 | 3 | 19245 | 0 | 0 | 0 | 19245 | True |
| FOLD_1 | 4 | 2030 | 4060 | 0 | 4060 | 6090 | True |
| FOLD_2 | 1 | 30 | 3 | 117 | 120 | 150 | True |
| FOLD_2 | 2 | 58214 | 0 | 0 | 0 | 58214 | True |
| FOLD_2 | 3 | 28913 | 0 | 0 | 0 | 28913 | True |
| FOLD_2 | 4 | 2843 | 5686 | 0 | 5686 | 8529 | True |
| FOLD_3 | 1 | 32 | 2 | 126 | 128 | 160 | True |
| FOLD_3 | 2 | 78950 | 0 | 0 | 0 | 78950 | True |
| FOLD_3 | 3 | 37224 | 0 | 0 | 0 | 37224 | True |
| FOLD_3 | 4 | 3794 | 7588 | 0 | 7588 | 11382 | True |

Orijinal TASK-14 synthetic kayıtları (`CTGAN_V1_*`) ile yeni kurtarılan kayıtlar (`CTGAN_V1_EXT_*`) ayrı `data/interim/synthetic/ctgan_recovery/` dizininde birleştirilerek extended partition'lar oluşturulmuştur. Severity 4 sayıları orijinal TASK-14 ile birebir aynıdır; Severity 2 ve 3 değiştirilmemiştir.

## 5. Quality Diagnostics (Original V1 vs. Recovery-Only vs. Extended Combined)

| scope | partition | rows | hard_invalid_records | missing_nonfinite_cells | temporal_unit_circle | exact_real_matches | exact_real_match_pct | synth_repeats | synth_repeat_pct | unique_vectors | state_bbox_outside | state_bbox_outside_pct | unseen_daylight | unseen_daylight_pct | sev1_rows | sev1_state_bbox_outside | sev1_state_bbox_outside_pct | sev1_unseen_daylight | sev1_unseen_daylight_pct | sev4_rows | sev4_state_bbox_outside | sev4_state_bbox_outside_pct | sev4_unseen_daylight | sev4_unseen_daylight_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | ORIGINAL_V1 | 11186 | 0 | 0 | True | 0 | 0 | 0 | 0 | 11186 | 10043 | 89.782 | 1443 | 12.9 | 1954 | 1870 | 95.701 | 217 | 11.105 | 9232 | 8173 | 88.529 | 1226 | 13.28 |
| FULL_TRAIN | RECOVERY_ONLY | 570 | 0 | 0 | True | 0 | 0 | 0 | 0 | 570 | 542 | 95.088 | 74 | 12.982 | 570 | 542 | 95.088 | 74 | 12.982 | 0 | 0 | 0 | 0 | 0 |
| FULL_TRAIN | EXTENDED_COMBINED | 11756 | 0 | 0 | True | 0 | 0 | 0 | 0 | 11756 | 10585 | 90.039 | 1517 | 12.904 | 2524 | 2412 | 95.563 | 291 | 11.529 | 9232 | 8173 | 88.529 | 1226 | 13.28 |
| FOLD_1 | ORIGINAL_V1 | 4064 | 0 | 0 | True | 0 | 0 | 0 | 0 | 4064 | 3644 | 89.665 | 605 | 14.887 | 4 | 4 | 100 | 0 | 0 | 4060 | 3640 | 89.655 | 605 | 14.901 |
| FOLD_1 | RECOVERY_ONLY | 96 | 0 | 0 | True | 0 | 0 | 0 | 0 | 96 | 93 | 96.875 | 16 | 16.667 | 96 | 93 | 96.875 | 16 | 16.667 | 0 | 0 | 0 | 0 | 0 |
| FOLD_1 | EXTENDED_COMBINED | 4160 | 0 | 0 | True | 0 | 0 | 0 | 0 | 4160 | 3737 | 89.832 | 621 | 14.928 | 100 | 97 | 97 | 16 | 16 | 4060 | 3640 | 89.655 | 605 | 14.901 |
| FOLD_2 | ORIGINAL_V1 | 5689 | 0 | 0 | True | 0 | 0 | 0 | 0 | 5689 | 4735 | 83.231 | 788 | 13.851 | 3 | 2 | 66.667 | 0 | 0 | 5686 | 4733 | 83.24 | 788 | 13.859 |
| FOLD_2 | RECOVERY_ONLY | 117 | 0 | 0 | True | 0 | 0 | 0 | 0 | 117 | 110 | 94.017 | 19 | 16.239 | 117 | 110 | 94.017 | 19 | 16.239 | 0 | 0 | 0 | 0 | 0 |
| FOLD_2 | EXTENDED_COMBINED | 5806 | 0 | 0 | True | 0 | 0 | 0 | 0 | 5806 | 4845 | 83.448 | 807 | 13.899 | 120 | 112 | 93.333 | 19 | 15.833 | 5686 | 4733 | 83.24 | 788 | 13.859 |
| FOLD_3 | ORIGINAL_V1 | 7590 | 0 | 0 | True | 0 | 0 | 0 | 0 | 7590 | 6348 | 83.636 | 972 | 12.806 | 2 | 2 | 100 | 0 | 0 | 7588 | 6346 | 83.632 | 972 | 12.81 |
| FOLD_3 | RECOVERY_ONLY | 126 | 0 | 0 | True | 0 | 0 | 0 | 0 | 126 | 123 | 97.619 | 10 | 7.937 | 126 | 123 | 97.619 | 10 | 7.937 | 0 | 0 | 0 | 0 | 0 |
| FOLD_3 | EXTENDED_COMBINED | 7716 | 0 | 0 | True | 0 | 0 | 0 | 0 | 7716 | 6471 | 83.865 | 982 | 12.727 | 128 | 125 | 97.656 | 10 | 7.812 | 7588 | 6346 | 83.632 | 972 | 12.81 |

Kabul edilen tüm recovery ve extended kayıtlarında hard-invalid = **0**, eksik/nonfinite = **0** ve temporal birim çember kontrolü **PASS**'tir. İlişkisel destek tanıları (State koordinat kutusu ve unseen Hour/Sunrise_Sunset) hem Severity 1 hem Severity 4 için ayrı raporlanmıştır. Sayısal üretim bütçesinin tamamlanması (veya kısmen tamamlanması) sentetik veri fidelity başarısı anlamına gelmez; kapsamlı fidelity/structure değerlendirmesi TASK-15'e bırakılmıştır.

## 6. Reproducibility (Fixed Prefix Replay), Representations & Future Contract

Her kapsamda aynı frozen checkpoint yeniden yüklenerek `seed=43` ile ilk `5.000` adaylık sabit sampling prefix'i (`FIRST_5000_CANDIDATE_BATCH_PREFIX`) yeniden oynatılmış ve ilk recovery batch'i (`B0001`) ile birebir digest eşitliği (`max_numeric_diff = 0.0`) doğrulanmıştır. Bu test sabit ilk batch prefix'ini kapsar; tüm recovery çıktısının baştan sona ikinci kez yeniden üretilmesi olarak raporlanmamaktadır.

Frozen `UnifiedPreprocessor.transform_completed_mixed_type()` ile tüm extended partition'ların model temsil boyutları (Full: 182/182/35; Folds: 153/154/172 ve TabNet 35) doğrulanmış ve pipeline hash'inin değişmediği kanıtlanmıştır. Mevcut 8.000 kayıtlık future TSTR utility budget (`configs/synthetic_utility_budget.json`) değiştirilmemiş ve utility pool üretilmemiştir.

## 7. Validation Checks & Resource Usage

| check | status |
| --- | --- |
| WORKING_DATASET_V1 remains LOCKED | PASS |
| Original TASK-14 PARTIAL status preserved before recovery | PASS |
| FULL_TRAIN recovery candidate cap & time budget respected | PASS |
| FULL_TRAIN recovery target budget reached (shortfall == 0) | PASS |
| FULL_TRAIN zero hard-invalid or wrong-class accepted records & unit-circle PASS | PASS |
| FULL_TRAIN fixed 5000-candidate prefix replay exact match verified | PASS |
| FULL_TRAIN extended representation dimensions match frozen pipeline | PASS |
| FULL_TRAIN full_train_recovery_sev1.parquet checksum verified | PASS |
| FULL_TRAIN full_train_extended_synthetic.parquet checksum verified | PASS |
| FULL_TRAIN full_train_recovery_provenance.parquet checksum verified | PASS |
| FOLD_1 recovery candidate cap & time budget respected | PASS |
| FOLD_1 recovery target budget reached (shortfall == 0) | PASS |
| FOLD_1 zero hard-invalid or wrong-class accepted records & unit-circle PASS | PASS |
| FOLD_1 fixed 5000-candidate prefix replay exact match verified | PASS |
| FOLD_1 extended representation dimensions match frozen pipeline | PASS |
| FOLD_1 fold_1_recovery_sev1.parquet checksum verified | PASS |
| FOLD_1 fold_1_extended_synthetic.parquet checksum verified | PASS |
| FOLD_1 fold_1_recovery_provenance.parquet checksum verified | PASS |
| FOLD_2 recovery candidate cap & time budget respected | PASS |
| FOLD_2 recovery target budget reached (shortfall == 0) | PASS |
| FOLD_2 zero hard-invalid or wrong-class accepted records & unit-circle PASS | PASS |
| FOLD_2 fixed 5000-candidate prefix replay exact match verified | PASS |
| FOLD_2 extended representation dimensions match frozen pipeline | PASS |
| FOLD_2 fold_2_recovery_sev1.parquet checksum verified | PASS |
| FOLD_2 fold_2_extended_synthetic.parquet checksum verified | PASS |
| FOLD_2 fold_2_recovery_provenance.parquet checksum verified | PASS |
| FOLD_3 recovery candidate cap & time budget respected | PASS |
| FOLD_3 recovery target budget reached (shortfall == 0) | PASS |
| FOLD_3 zero hard-invalid or wrong-class accepted records & unit-circle PASS | PASS |
| FOLD_3 fixed 5000-candidate prefix replay exact match verified | PASS |
| FOLD_3 extended representation dimensions match frozen pipeline | PASS |
| FOLD_3 fold_3_recovery_sev1.parquet checksum verified | PASS |
| FOLD_3 fold_3_extended_synthetic.parquet checksum verified | PASS |
| FOLD_3 fold_3_recovery_provenance.parquet checksum verified | PASS |
| All extended synthetic IDs globally unique across all 4 partitions | PASS |
| Combined recovery provenance checksum verified | PASS |
| All prior TASK01-14 reports, configs, checkpoints, scripts & utility budget unchanged | PASS |
| All prior data/interim files (including TASK-14 checkpoints & V1 synthetic) unchanged | PASS |
| All 5 CSV tables and 3 English 300 DPI figures exist and verify | PASS |

| scope | generated_candidates | sampling_batches | sampling_seconds | prefix_replay_seconds | scope_elapsed_seconds | cpu_threads |
| --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 40000 | 8 | 2.5032 | 0.4791 | 11.2022 | 4 |
| FOLD_1 | 245000 | 49 | 22.6191 | 0.4816 | 29.3464 | 4 |
| FOLD_2 | 435000 | 87 | 37.466 | 0.7002 | 46.5067 | 4 |
| FOLD_3 | 335000 | 67 | 27.1453 | 0.3736 | 34.6888 | 4 |

Controller resource snapshot:

```json
{
  "execution_seconds": 125.644,
  "peak_process_ram_bytes": 773554176,
  "peak_process_ram_mib": 737.72,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
```


## 8. Final Status & Limitations

**COMPLETE_WITH_WARNINGS — READY_FOR_TASK15**. SMOTENC ile eşit augmentation sayısı karşılaştırması yapılsa bile CTGAN'ın 30.000 fit sınırı ve yüksek reddetme oranlı rejection sampling mekanizması iki yöntemin üretim dinamiklerindeki yapısal farkları ortadan kaldırmaz. TASK-14A tamamlandı; TASK-15 başlatılmadı.
