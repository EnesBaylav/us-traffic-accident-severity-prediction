# TASK-11 — Encoding, Scaling & Temporal Feature Engineering

Durum: **COMPLETE_WITH_WARNINGS / READY_FOR_TASK12**. TASK12 başlatılmadı.

150.000 academic TRAIN ve 50.000 guarded VALIDATION işlendi. TASK10'un
academic TRAIN fitted B0/A1 imputer'ları checksum, üyelik, parametre ve sürüm
doğrulamasıyla yeniden kullanıldı; imputer'lar yeniden eğitilmedi.

- Primary: 29 base + 6 cyclical = **35** pre-encoding feature.
- Primary nominal: 8 attribute → **155** one-hot sütun; P1/P2 toplam **182**.
- Independent No-Weather: **26** pre-encoding; P1/P2 **81** sütun.
- P3 TabNet için embedding sözleşmesi: primary **35**, No-Weather **26** sütun.
- B0 sonrası yedi numerical weather sütununda IQR=0: StandardScaler fallback.
- A1 sonrası dokuz numeric sütunun tamamında IQR>0: robust IQR scaling.
- Validation'da Weather_Condition için dört unknown kayıt (%0,008); diğer
  attribute'larda unknown yok. Normalization yalnız tanısal, uygulanmadı.

Kullanım:

```powershell
.\.venv\Scripts\python.exe src\11_encoding_scaling.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task11_features.py
```

İlk komut TASK11'in TRAIN-only encoder/scaler istatistiklerini ve çıktılarını
yeniden oluşturur; önceki deneyleri çalıştırmaz. Yalnız on-demand transform:

```python
import sys
sys.path.insert(0, "src")
from feature_engineering_io import load_pipeline

pipeline = load_pipeline("MVI-B0", "PRIMARY")  # veya NO_WEATHER
# features: raw_row_index ile indekslenmiş prepared/injected özellik tablosu
# start_times: aynı indeks/sıraya sahip recorded Start_Time Series
matrix = pipeline.transform(features, start_times, kind="P1_PERCEPTRON")
# P2_LIGHTGBM: ölçekleme yok; P3_TABNET: integer-valued kategori ID hücreleri.
# P1/P3 varsayılan ROBUST_FALLBACK; scaler="STANDARD" karşılaştırma seçeneği.
```

Tam matrisler kalıcı olarak kopyalanmadı. Transformer/membership ve ölçülen
matrix shape/density/buffer memory kayıtları üzerinden ihtiyaçta üretilir.
No-Weather ayrı 20 base sütundan öğrenir; primary weather imputer'ını kullanmaz.
B0/A1 No-Weather adları aynı bağımsız kontrolü paylaşır. Her temporal CV fold'unda
imputer, encoder ve scaler yeniden fold-train üzerinde öğrenilmelidir.

Raporlar:

- [Ana rapor](reports/tasks/TASK_11_REPORT.md)
- [EN/TR sunum notları](reports/tasks/TASK_11_PRESENTATION_NOTES.md)
- [Özet](reports/tasks/TASK_11_SUMMARY.json)
- [Model representation manifest](configs/model_representation_manifest.json)
- 12 CSV: `reports/tables/`; 8 adet 300 DPI PNG: `reports/figures/encoding_scaling/`
- Fitted yerel bileşenler: `data/interim/feature_engineering/`

29-feature akademik %5 PASS korundu. 35-feature whole-working hesap
**koşullu %4,142857**: TEST temporal missingness ölçülmedi; bütün 35-feature için
PASS ilan edilmedi ve 75.000 ek hücre maskelenmedi. A1 academic convergence
uyarısı korundu. TEST/truth açılmadı; classifier eğitilmedi, sentetik veri üretilmedi.
Joblib dosyaları yalnız güvenilir yerel proje artefact'ları olarak yüklenmelidir.
