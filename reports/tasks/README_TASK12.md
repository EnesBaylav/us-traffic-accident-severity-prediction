# TASK-12 — Reproducible & Leakage-Safe Preprocessing Pipeline

TASK13'e geçilmedi. Bu aşama preprocessing entegrasyonu ve smoke testleri içindir;
classifier/generator eğitimi veya yeni missingness injection gerçekleştirmez.

Ortak API: `src/unified_preprocessing.py`. Dört varyant:

- `P0_PRIMARY_B0`: academic injected TRAIN, median/mode.
- `P1_PRIMARY_A1`: academic injected TRAIN, mevcut iterative yapılandırma.
- `C0_NO_WEATHER`: bağımsız 26 özellikli kontrol.
- `C1_GUARDED_B0`: academic injection uygulanmamış original guarded TRAIN.

Full-TRAIN P0/P1/C0 TASK11 frozen bileşenlerini yeniden kullanır. Fold'lar ve C1
kendi yetkili training üyeliğinde fresh öğrenir. Her fold evaluation girdisi
original guarded veridir; mevcut academic maskeler evaluation'a uygulanmaz.

```powershell
.\.venv\Scripts\python.exe src\12_preprocessing_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task12_pipeline.py
```

İlk komut aynı TASK12 pipeline checkpoint'leri varsa doğrulayarak yeniden kullanır.
Önceki TASK01–11 analiz ve deneylerini çalıştırmaz. Yeni fold tasarımı mevcut
reconstruction split'ini değiştirmez. Genel pipeline/context API kullanımı:

```python
import sys
sys.path.insert(0, "src")
from pipeline_registry import load_registered_pipeline
from unified_preprocessing import PreparedBatch

pipeline = load_registered_pipeline(
    "P0_PRIMARY_B0__FOLD_1", fit_scope="FOLD_TRAIN", fold_id="FOLD_1"
)
# x: yetkili fold evaluation üyeleri, raw_row_index ile indekslenmiş guarded tablo.
# meta: aynı indeks/sırada, yalnız Start_Time sütunu.
batch = PreparedBatch(x, meta, "GUARDED", "FOLD_EVALUATION", "GUARDED_ORIGINAL")
matrix = pipeline.transform(batch, "P2_LIGHTGBM")
completed = pipeline.transform_mixed_type(batch)
# completed mixed veriyi tekrar imputer veya timestamp guard'a sokmayın.
matrix_again = pipeline.transform_completed_mixed_type(completed, "P2_LIGHTGBM")
```

Fresh fold fit için `PipelineConfig`, izinli exact fit/evaluation üyelikleri ile
`FitContext` ve fresh `UnifiedPreprocessor(config, context).fit(train_batch)`
kullanın. Context dosyadan veya CV manifestinden oluşturulmalı; validation üyeleri
TRAIN gibi yeniden adlandırılarak fit'e verilse bile exact membership kontrolü
reddeder. Full-TRAIN artefact fold scope'a yüklenemez.

`generator_input(completed_fit, "SMOTENC"/"CTGAN", separate_target)` yalnız gerçek
yetkili training üyelerini kabul eder. Sin/cos yerine discrete Hour/DayOfWeek/Month
yardımcıları kullanır. Gelecekte generated frame için `completed_from_generator`
inverse/domain/provenance kontrolü yapar; frozen real-only transformer'lar değişmez.
Synthetic namespace ayrı string ID, fake source raw index veya measurement time yok.
Bu görevde synthetic-contract testleri yalnız küçük fixture'lardır.

P1/P2 full primary = 182, No-Weather = 81 sütun; P3 primary=35, No-Weather=26.
Fold vocabulary boyutu ayrı ölçülür. LightGBM sözleşmesi `zero_as_missing=False`;
TabNet unknown ID=0 geçerli olsa da embedding'in öğrenildiği varsayılmaz.
Standard ve Robust+fallback seçenekleri korunur; bu görev kazanan seçmez.

Rapor: [TASK_12_REPORT.md](reports/tasks/TASK_12_REPORT.md).
Sunum: [TASK_12_PRESENTATION_NOTES.md](reports/tasks/TASK_12_PRESENTATION_NOTES.md).
Manifest: [preprocessing_pipeline_manifest.json](configs/preprocessing_pipeline_manifest.json).
Fitted pipeline'lar, üyelikler ve küçük validation representation örnekleri
`data/interim/pipeline/` altındadır. Büyük full matrix kopyaları kaydedilmez.

Üç expanding fold'da dört sınıf vardır; ikinci evaluation döneminde Severity=1
yalnız iki kayıt içerdiği için gelecekteki sınıf bazlı skorlar dikkatle yorumlanmalı.
TEST/truth kapalı, fuzzy duplicate riski NOT_MEASURED, 35-feature whole-working
akademik uygunluk conditional/PENDING olarak korunur. Joblib yalnız güvenilir
yerel proje artefact'ı olarak yüklenir. API koruması OS güvenlik sınırı değildir.
