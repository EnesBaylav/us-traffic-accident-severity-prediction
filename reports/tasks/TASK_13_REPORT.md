# TASK-13 — SMOTENC Synthetic Data Generation

## 1. Executive Summary

Gerçek SMOTENC çalışması tamamlandı. Full-TRAIN **11.756** synthetic (Severity1=2.524, Severity4=9.232); 150.000 gerçek kayıt korunarak augmented=161.756. FOLD1=4.160, FOLD2=5.806, FOLD3=7.716; toplam ayrı partitionlarda 29.438 synthetic kayıt. Bütün hedef bütçeler karşılandı. 59 kontrol ve 6 fixture PASS. Bu sonuç classifier iyileşmesi veya kapsamlı fidelity/utility kanıtı değildir.

## 2. Scope, Dependencies and Frozen Sources

Yalnız P0_PRIMARY_B0 frozen full/fold pipeline'ları, academic TRAIN ve TRAIN metadata kullanıldı. VALIDATION/TEST/truth, raw CSV/full DuckDB içerikleri açılmadı. TASK12 loader normalde evaluation üyeliğini de okuduğundan TASK13 için **yalnız TRAIN membership okuyan** checksum/scope/version kontrollü adapter kullanıldı. Saved pipeline içinde bulunan eski evaluation ID grant'leri donor kaynağı değildir ve evaluation özellikleri yüklenmedi. Önceki preprocessing fit'leri tekrarlanmadı; imputer/scaler/vocabulary değişmedi. imbalanced-learn 0.14.2 ve zorunlu sklearn-compat 0.1.6 --no-deps ile eklendi; core sklearn 1.9.1, NumPy 2.3.3, pandas 2.3.3 korundu, pip check geçti. Ek pinler requirements-task13.txt içindedir. [SMOTENC API](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html).

## 3. Predeclared Class-specific Strategy

| scope | Severity | real_count | synthetic_count | augmented_count | real_records_retained |
| --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 631 | 2524 | 3155 | True |
| FULL_TRAIN | 2 | 101674 | 0 | 101674 | True |
| FULL_TRAIN | 3 | 43079 | 0 | 43079 | True |
| FULL_TRAIN | 4 | 4616 | 9232 | 13848 | True |
| FOLD_1 | 1 | 25 | 100 | 125 | True |
| FOLD_1 | 2 | 38700 | 0 | 38700 | True |
| FOLD_1 | 3 | 19245 | 0 | 19245 | True |
| FOLD_1 | 4 | 2030 | 4060 | 6090 | True |
| FOLD_2 | 1 | 30 | 120 | 150 | True |
| FOLD_2 | 2 | 58214 | 0 | 58214 | True |
| FOLD_2 | 3 | 28913 | 0 | 28913 | True |
| FOLD_2 | 4 | 2843 | 5686 | 8529 | True |
| FOLD_3 | 1 | 32 | 128 | 160 | True |
| FOLD_3 | 2 | 78950 | 0 | 78950 | True |
| FOLD_3 | 3 | 37224 | 0 | 37224 | True |
| FOLD_3 | 4 | 3794 | 7588 | 11382 | True |

Severity1 final real×5, Severity4 real×3; synthetic ek bütçe sırasıyla 4×real ve 2×real. Severity2/3 unchanged. Sampler dictionary'si eklenecek sayılar değildir: eligible sampler class count + fixed synthetic budget = desired final sampler count. Suspicious donor dışarıda olsa bile budget azaltılmadı. Undersampling ve auto-full-balancing yok. TASK14 CTGAN aynı full/fold budget ve donor eligibility politikasını kullanacak.

## 4. Donor Eligibility and SMOTENC Configuration

Full-TRAIN 150.000 real, 149.999 eligible donor. raw_row_index=2638812 gözlemi (703,1 mph, Severity2) yalnız generator pool'dan çıkarıldı; real TRAIN'de kaldı ve frozen scaler bu gözlemin etkisini taşımayı sürdürüyor. Bu bir fiziksel geçersizlik veya gerçek satır silme kararı değildir. Diğer statistical outlier'lar otomatik dışlanmadı. Her scope'un gerçek excluded listesi manifesttedir. 32 mixed feature: dokuz scaled numeric, sekiz nominal, 12 Boolean, Hour/weekday/month =23 discrete. Severity ayrı target; timestamp/index/Source/availability/audit predictor değildir. Seed=42, gerçek çalışmalarda k=5. Önceden fallback min(5,eligible_class_count−1); count<2 unsupported failure. API tek k desteklediği için yalnız gerekirse target sınıflar k değerine göre ayrı sampler gruplarına ayrılır; bu çalışmada k=5 yeterliydi.

## 5. Full and Fold-specific Generation

| scope | real_rows | eligible_donors | generator_only_excluded_donors | synthetic_rows | augmented_rows | imbalance_ratio_before | imbalance_ratio_after | k_neighbors | same_seed_reproducible | roundoff_corrected_cells | synthetic_real_exact_matches | synthetic_synthetic_repeated_after_first | unique_synthetic_feature_vectors | state_coordinate_outside_observed_train_bounding_box | unseen_train_hour_sunrise_sunset_pairs | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 150000 | 149999 | 1 | 11756 | 161756 | 161.132 | 32.2263 | 5 | True | 0 | 6 | 4 | 11752 | 3421 | 66 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_1 | 60000 | 60000 | 0 | 4160 | 64160 | 1548 | 309.6 | 5 | True | 0 | 0 | 0 | 4160 | 1482 | 35 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_2 | 90000 | 89999 | 1 | 5806 | 95806 | 1940.47 | 388.093 | 5 | True | 0 | 3 | 3 | 5803 | 1876 | 33 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |
| FOLD_3 | 120000 | 119999 | 1 | 7716 | 127716 | 2467.19 | 493.438 | 5 | True | 0 | 4 | 3 | 7713 | 2334 | 42 | Statistical support diagnostics only; neither confirmed state-border invalidity nor verified daylight-hour inconsistency; not automatic rejection |

Her scope ayrı child process'te kendi frozen P0 fit üyeliği ve scaler/vocabulary'sini kullanır. Full synthetic fold'lara taşınmaz; fold evaluation donor/scaler/category kaynağı değildir. Maskeler değişmedi, yeni injection yapılmadı. k veya oran model performansına göre seçilmedi. SMOTENC real-prefix feature/target eşitliği gerçek çıktı üzerinde doğrulandıktan sonra synthetic suffix ayrıldı. Daha sonra aynı seed ile her scope'ta **gerçek ikinci generation** yapılıp exact numeric/category/target digest eşitliği kontrol edildi; ikinci çıktı ayrı eğitim artefact'ı sayılmadı.

## 6. Numerical, Categorical and Temporal Validity

Her synthetic numeric original units'e mevcut TRAIN-fitted inverse scaler ile döndürüldü. Abs inverse roundoff toleransı **1e-10 original units**; yalnız bu tolerans içinde bound dışına taşan değer sınıra snap edilebilir. Büyük ihlalde fail/invalid artifact, sessiz clipping veya gerçek kopya ile bütçe doldurma yok. Full-TRAIN roundoff correction sayısı 0; tüm scope kayıtları inverse_roundoff_corrections.json içindedir. No missing/nonfinite; lat/lng/humidity/positive pressure/nonnegative wind/visibility/precipitation, FIT nominal domains, tam 0/1 Boolean ve integral hour0..23/weekday0..6/month1..12 doğrulandı. Pressure için mevcut imputed-only pipeline lower epsilon=1e-6 korunur; temperature/wind-chill için yeni limit yok. Real observations değiştirilmedi.

Discrete helper'lardan registered components_to_cyclical ile altı sin/cos türetildi; her pair unit-circle testini geçti. Fake Start_Time/Weather_Timestamp oluşturulmadı. Tüm original-unit feature min/max/domain kontrolleri smotenc_feature_validity.csv dosyasındadır.

## 7. Relational Diagnostics and Limits

Hard domain validity, ilişkisel gerçekçilik garantisi değildir. Synthetic State için TRAIN'de gözlenen latitude/longitude axis-aligned min/max kutusu ve observed Hour/Sunrise_Sunset çift desteği kontrol edildi. Full-TRAIN'de **3421** kayıt State'in TRAIN bounding box'u dışında; **66** hour/daylight çifti TRAIN'de görülmedi. Bunlar doğrulanmış state boundary/meteorological daylight hataları değildir; yalnız observed support diagnostics. Silme, ek hard limit veya üretim sonrası yeniden tuning uygulanmadı. Coğrafi State sınırı, tarih/timezone ve gerçek hava doğruluğu burada teyit edilmedi. TASK15'te ayrıntılı fidelity/structure incelemesi gereklidir; kaliteli/modelde yararlı oldukları bu görevde iddia edilmez.

## 8. Duplicates and Provenance

| scope | target_class | generated_rows | synthetic_real_exact_match_rows | same_class_real_exact_match_rows | synthetic_synthetic_repeated_after_first | within_class_repeated_after_first | synthetic_duplicate_group_member_rows | unique_feature_vectors | numeric_policy | duplicates_removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 1 | 2524 | 1 | 1 | 2 | 2 | 4 | 2522 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FULL_TRAIN | 4 | 9232 | 5 | 5 | 2 | 2 | 4 | 9230 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_1 | 1 | 100 | 0 | 0 | 0 | 0 | 0 | 100 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_1 | 4 | 4060 | 0 | 0 | 0 | 0 | 0 | 4060 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_2 | 1 | 120 | 0 | 0 | 0 | 0 | 0 | 120 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_2 | 4 | 5686 | 3 | 3 | 3 | 3 | 5 | 5683 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_3 | 1 | 128 | 0 | 0 | 0 | 0 | 0 | 128 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |
| FOLD_3 | 4 | 7588 | 4 | 4 | 3 | 3 | 5 | 7585 | Exact float64 original units, -0=+0, no rounding/tolerance; literal categories; Boolean/helpers int64 | False |

Exact duplicate policy: original-unit float64 equality, signed zero canonical +0, **numeric tolerance=0**, rounding yok; literal string, Boolean/helper int64. Full feature equality merge'leri kullanıldı, hash-collision tahminine dayanılmadı. Target hariç feature vectors ve same-class matches ayrı ölçüldü. Repeated-after-first, duplicate group member ve unique vectors ayrı alanlardır. Full synthetic 11.756 generated / 11752 unique feature vectors; 6 synthetic-real matches ve 4 repeated-after-first. Hiçbiri sessizce silinmedi.

Her satır scope'a özgü benzersiz synthetic_id ve method/experiment/scope/fold/class/seed/source pipeline SHA/donor membership SHA/imputation bilgisi taşır. Exact donor/neighbor ancestry public API'den güvenilir biçimde alınamadığı için **NOT_AVAILABLE**. Sahte parent veya source row index üretilmedi. Synthetic weather ölçülmüş observation olarak etiketlenmedi.

## 9. Frozen Model Representation Integration

| scope | representation | rows | columns | shape | dtype | format | measured_matrix_buffer_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | P1_PERCEPTRON | 11756 | 182 | (11756, 182) | float64 | CSR_SPARSE | 3291108 |
| FULL_TRAIN | P2_LIGHTGBM | 11756 | 182 | (11756, 182) | float64 | CSR_SPARSE | 3153948 |
| FULL_TRAIN | P3_TABNET | 11756 | 35 | (11756, 35) | float64 | DENSE | 3291680 |
| FOLD_1 | P1_PERCEPTRON | 4160 | 153 | (4160, 153) | float64 | CSR_SPARSE | 1155924 |
| FOLD_1 | P2_LIGHTGBM | 4160 | 153 | (4160, 153) | float64 | CSR_SPARSE | 1155672 |
| FOLD_1 | P3_TABNET | 4160 | 35 | (4160, 35) | float64 | DENSE | 1164800 |
| FOLD_2 | P1_PERCEPTRON | 5806 | 154 | (5806, 154) | float64 | CSR_SPARSE | 1615232 |
| FOLD_2 | P2_LIGHTGBM | 5806 | 154 | (5806, 154) | float64 | CSR_SPARSE | 1614920 |
| FOLD_2 | P3_TABNET | 5806 | 35 | (5806, 35) | float64 | DENSE | 1625680 |
| FOLD_3 | P1_PERCEPTRON | 7716 | 172 | (7716, 172) | float64 | CSR_SPARSE | 2147296 |
| FOLD_3 | P2_LIGHTGBM | 7716 | 172 | (7716, 172) | float64 | CSR_SPARSE | 2057356 |
| FOLD_3 | P3_TABNET | 7716 | 35 | (7716, 35) | float64 | DENSE | 2160480 |

Full synthetic P1/P2 182, P3 35 sütun. Fold vocabulary'si kendi pipeline'ına bağlıdır; zorla182 yapılmadı. Completed synthetic input raw timestamp guard veya imputer'a tekrar girmez. Frozen P1/P2/P3 transformer'ları yalnız transform eder. LightGBM zero_as_missing=False sözleşmesi korunur; TabNet unknown ID0 geçerliliği öğrenilmiş embedding garantisi değildir. Full matrices kaydedilmez; buffer memory gerçek transient matrislerden ölçüldü. Classifier eğitilmedi.

## 10. Storage and On-demand Augmentation

data/interim/synthetic/smotenc/ altında yalnız dört synthetic partition, provenance ve donor membership sidecar dosyaları kaydedildi. Parquet32 original-unit mixed feature/helper + Severity + synthetic_id içerir; nihai model girdisi35, helper alanlar ek model özelliği sayılmaz. 150.000 real satırın her deney için yeni kopyası oluşturulmadı. smotenc_dataset.augmented_representation(scope, representation) mevcut real TRAIN ve **aynı scope** synthetic partition'ını frozen transformer ile on-demand birleştirir; bu görev bu fonksiyonla classifier eğitmez. Source/artefact SHA kayıtları manifest/index içinde doğrulandı.

## 11. CTGAN and Future Utility Contract

TASK14 bütçesi full Severity1=2524, Severity4=9232; fold budget'ları da aynıdır. Aynı suspicious donor exclusion politikasını kullanması sözleşmeye kaydedildi. Bu minority-only augmentation seti dört sınıflı pure synthetic TSTR için yeterli değildir. TASK16 için ayrı **dört sınıflı, eşit sınıf bütçeli** synthetic-only utility pool planı vardır; fit scope, donor sampling ve kesin budget sonraki görevde belirlenecek. Burada utility pool üretilmedi. TRTR, TSTR ve real+synthetic augmentation ayrı deneyler olarak korunur; hiçbir başarı artışı sonucu hesaplanmadı.

## 12. Validation and Resource Usage

| check | status |
| --- | --- |
| WORKING_DATASET_V1 locked and TASK12 READY_FOR_TASK13 | PASS |
| Prespecified augmentation counts are frozen, minority only, no full balancing | PASS |
| Installed SMOTENC supports required API and frozen core versions unchanged | PASS |
| Pinned added dependency requirements are compatible without core upgrades | PASS |
| Six fixtures validate mixed sampling, final-count semantics, neighbor eligibility, separation, isolation and seed | PASS |
| FULL_TRAIN exact fixed synthetic class budgets reconcile | PASS |
| FULL_TRAIN real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FULL_TRAIN pipeline scope/membership identity correct and no evaluation donors | PASS |
| FULL_TRAIN actual donor IDs exactly authorized fit IDs minus the one suspicious reference | PASS |
| FULL_TRAIN output finite, complete, domains valid and temporal unit circles hold | PASS |
| FULL_TRAIN real-prefix verified before synthetic suffix extraction | PASS |
| FULL_TRAIN same-seed actual generation reproducible and frozen preprocessing unchanged | PASS |
| FULL_TRAIN synthetic representation shapes match own pipeline | PASS |
| FULL_TRAIN full_train_synthetic.parquet saved checksum verified | PASS |
| FULL_TRAIN full_train_provenance.parquet saved checksum verified | PASS |
| FULL_TRAIN full_train_eligible_donors.parquet saved checksum verified | PASS |
| FULL_TRAIN synthetic IDs unique, separated namespace and no fake source IDs/timestamps | PASS |
| FOLD_1 exact fixed synthetic class budgets reconcile | PASS |
| FOLD_1 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_1 pipeline scope/membership identity correct and no evaluation donors | PASS |
| FOLD_1 actual donor IDs exactly authorized fit IDs minus the one suspicious reference | PASS |
| FOLD_1 output finite, complete, domains valid and temporal unit circles hold | PASS |
| FOLD_1 real-prefix verified before synthetic suffix extraction | PASS |
| FOLD_1 same-seed actual generation reproducible and frozen preprocessing unchanged | PASS |
| FOLD_1 synthetic representation shapes match own pipeline | PASS |
| FOLD_1 fold_1_synthetic.parquet saved checksum verified | PASS |
| FOLD_1 fold_1_provenance.parquet saved checksum verified | PASS |
| FOLD_1 fold_1_eligible_donors.parquet saved checksum verified | PASS |
| FOLD_1 synthetic IDs unique, separated namespace and no fake source IDs/timestamps | PASS |
| FOLD_2 exact fixed synthetic class budgets reconcile | PASS |
| FOLD_2 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_2 pipeline scope/membership identity correct and no evaluation donors | PASS |
| FOLD_2 actual donor IDs exactly authorized fit IDs minus the one suspicious reference | PASS |
| FOLD_2 output finite, complete, domains valid and temporal unit circles hold | PASS |
| FOLD_2 real-prefix verified before synthetic suffix extraction | PASS |
| FOLD_2 same-seed actual generation reproducible and frozen preprocessing unchanged | PASS |
| FOLD_2 synthetic representation shapes match own pipeline | PASS |
| FOLD_2 fold_2_synthetic.parquet saved checksum verified | PASS |
| FOLD_2 fold_2_provenance.parquet saved checksum verified | PASS |
| FOLD_2 fold_2_eligible_donors.parquet saved checksum verified | PASS |
| FOLD_2 synthetic IDs unique, separated namespace and no fake source IDs/timestamps | PASS |
| FOLD_3 exact fixed synthetic class budgets reconcile | PASS |
| FOLD_3 real TRAIN retained; classes 2/3 unchanged; no undersampling | PASS |
| FOLD_3 pipeline scope/membership identity correct and no evaluation donors | PASS |
| FOLD_3 actual donor IDs exactly authorized fit IDs minus the one suspicious reference | PASS |
| FOLD_3 output finite, complete, domains valid and temporal unit circles hold | PASS |
| FOLD_3 real-prefix verified before synthetic suffix extraction | PASS |
| FOLD_3 same-seed actual generation reproducible and frozen preprocessing unchanged | PASS |
| FOLD_3 synthetic representation shapes match own pipeline | PASS |
| FOLD_3 fold_3_synthetic.parquet saved checksum verified | PASS |
| FOLD_3 fold_3_provenance.parquet saved checksum verified | PASS |
| FOLD_3 fold_3_eligible_donors.parquet saved checksum verified | PASS |
| FOLD_3 synthetic IDs unique, separated namespace and no fake source IDs/timestamps | PASS |
| All full/fold synthetic IDs globally unique and partitions distinct | PASS |
| Combined provenance row count and checksum verify | PASS |
| Previous TASK01-12 reports/configs/modules and base requirements unchanged | PASS |
| Previous real datasets, masks, pipeline artifacts, and unread validation/test/truth stats unchanged | PASS |
| Eight tables and five English 300 DPI presentation figures exist | PASS |
| All new synthetic/provenance/membership/result artifact checksums verify | PASS |

| scope | generation_seconds | same_seed_reproduction_seconds | scope_execution_seconds | peak_scope_process_ram_mib | resource_scope |
| --- | --- | --- | --- | --- | --- |
| FULL_TRAIN | 36.921 | 35.8048 | 81.697 | 886.68 | Independent scope child process; peak includes loading, generation, duplicate checks and transforms |
| FOLD_1 | 8.72759 | 7.50229 | 20.79 | 422.16 | Independent scope child process; peak includes loading, generation, duplicate checks and transforms |
| FOLD_2 | 13.4847 | 10.0667 | 28.896 | 542.84 | Independent scope child process; peak includes loading, generation, duplicate checks and transforms |
| FOLD_3 | 13.3974 | 13.0934 | 31.846 | 709.37 | Independent scope child process; peak includes loading, generation, duplicate checks and transforms |

Controller resource snapshot:

```json
{
  "execution_seconds": 102.12,
  "peak_process_ram_bytes": 370012160,
  "peak_process_ram_mib": 352.87,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
```

Sequential isolated child processes; parent peak excludes child memory; independent child peaks reported separately. Full worker bağımsız önce tamamlanıp controller tarafından checksumla yeniden kullanıldı; original generation/replay süreleri ve child peak RAM korunur. Çoklu invocation boyunca uçtan uca toplam wall time NOT_MEASURED; controller ve ayrı scope elapsed değerleri ayrı raporlanır. Kaynak ölçümü her process'in son küçük rapor yazımından hemen önce alınır.

## 13. Presentation Materials

Sekiz CSV ve beş İngilizce 300 DPI PNG hazır. smotenc_presentation_examples.csv gerçek **REAL_IMPUTED_TRAIN** ve **SYNTHETIC_SMOTENC** örneklerini ayrı etiketler; real-imputed örneklerdeki weather tamamen gözlenmiş veri diye sunulmaz. Sunum notlarında beş EN/TR cevap vardır. Önceki analizler/grafikler yeniden çalıştırılmadı.

## 14. Final Status and Limitations

**COMPLETE_WITH_WARNINGS — READY_FOR_TASK14.** Very-low real minority support augmentation ile bağımsız gözlem sayısına dönüşmez. Bazı synthetic vectors exact tekrar veya train-support dışı kombinasyon içerir; kayıplar gizlenmedi. Frozen scaler suspicious değer etkisini taşır; ancestry unavailable, detaylı fidelity/utility sonraki görevlerdedir. Academic35 conditional/PENDING korundu. VALIDATION/TEST/truth kapalı, classifier/CTGAN yok; TASK14 başlatılmadı.
