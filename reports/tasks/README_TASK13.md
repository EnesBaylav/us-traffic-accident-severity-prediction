# TASK-13 — SMOTENC Synthetic Data Generation

Sabit bütçeli gerçek SMOTENC üretimi, aynı seed ile tekrar üretim ve model
representation entegrasyonu tamamlandı. Classifier/CTGAN eğitilmedi; TASK14'e
geçilmedi. VALIDATION, TEST ve truth içerikleri açılmadı.

| Scope | Real TRAIN | Synthetic | On-demand augmented |
| --- | ---: | ---: | ---: |
| FULL_TRAIN | 150000 | 11756 | 161756 |
| FOLD_1 | 60000 | 4160 | 64160 |
| FOLD_2 | 90000 | 5806 | 95806 |
| FOLD_3 | 120000 | 7716 | 127716 |

Full augmentation: Severity1 +2524, Severity4 +9232; Severity2/3 unchanged.
Şüpheli 703,1 mph kaydı yalnız generator donor eligibility dışında; real TRAIN
ve frozen preprocessing korunur. Scaler'ın bu gözlemden etkilenmiş olması sürer.

Bağımlılıklar mevcut core sürümler yükseltilmeden eklendi: imbalanced-learn0.14.2
ve sklearn-compat0.1.6. Sabit pinler `requirements-task13.txt` içindedir.

```powershell
.\.venv\Scripts\python.exe src\13_smotenc_generation.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task13_smotenc.py
```

İlk komut tamamlanmış scope checkpoint'lerini checksumla doğrulayarak yeniden
kullanır. Yeni imputer/encoder/scaler fit veya class-budget araması yapmaz.
Sampler dictionary final *eligible input + synthetic budget* sayılarıdır.
Seed42, k5; yalnız önceden tanımlanmış düşük donor-count fallback'i kullanılabilir.

Yalnız synthetic kayıtlar `data/interim/synthetic/smotenc/` altında Parquet
olarak kaydedildi; 150000 real kaydın kopyası tutulmadı. Her Parquet synthetic_id,
Severity ve original-unit32 mixed feature/helper içerir; cyclical6 alan ihtiyaçta
türetilir. Synthetic weather ölçülmüş observation değildir; exact ancestry
NOT_AVAILABLE. Duplicate kayıtlar silinmedi.

```python
import sys
sys.path.insert(0, "src")
from smotenc_dataset import augmented_representation, synthetic_partition

# TRAIN-only, temporary matrix; model fit yapılmaz ve full matrix diske yazılmaz.
X, y, row_keys = augmented_representation("FULL_TRAIN", "P2_LIGHTGBM")
# Fold için kendi partition'ı: augmented_representation("FOLD_1", ...)
# Synthetic-only completed mixed view; bütün 4 sınıflı TSTR pool'u değildir:
pipeline, mixed, synthetic_y = synthetic_partition("FULL_TRAIN")
X_synthetic = pipeline.transform_completed_mixed_type(mixed, "P3_TABNET")
```

Full model shapes: P1/P2 synthetic11756×182; P3 synthetic11756×35.
Fold P1/P2 sayıları kendi vocabulary'sine göre153/154/172; P335.
Full-TRAIN synthetic kayıtlarını fold'lara aktarmayın. Frozen real-only
preprocessors augmentation üzerinde yeniden öğrenilmez. CTGAN aynı budget ve
donor exclusion politikasını kullanacak. Dört sınıflı, eşit class-budget synthetic
utility pool ayrı bir sonraki görev tasarımıdır; burada üretilmedi.

Full sonuçlarda 6 synthetic-real exact match ve4 synthetic repeat-after-first
vardır (11752 unique vectors). 3421 State-coordinate observed TRAIN bounding-box
ve66 hour/daylight pair support uyarısı bulunur. Bunlar doğrulanmış coğrafi veya
meteorolojik hard-invalidlik değildir; validity, fidelity/utility kanıtı değildir.
Nadir sınıftaki independent real observation sayısı oversampling ile artmaz.

[Rapor](reports/tasks/TASK_13_REPORT.md) ·
[EN/TR sunum](reports/tasks/TASK_13_PRESENTATION_NOTES.md) ·
[Generation manifest](configs/smotenc_generation_manifest.json)
