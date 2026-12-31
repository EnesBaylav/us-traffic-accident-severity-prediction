# TASK-10 — Baseline & Advanced Imputation Evaluation

Durum: COMPLETE_WITH_WARNINGS / READY_FOR_TASK11. TASK11 başlatılmadı.

- Ana rapor: [TASK_10_REPORT.md](reports/tasks/TASK_10_REPORT.md)
- EN/TR sunum notları: [TASK_10_PRESENTATION_NOTES.md](reports/tasks/TASK_10_PRESENTATION_NOTES.md)
- Sayısal özet: [TASK_10_SUMMARY.json](reports/tasks/TASK_10_SUMMARY.json)
- Kilitli tahminler ve dört fitted imputer: `data/interim/imputation_evaluation/`
- Tablolar: `reports/tables/imputation_*.csv`; 300 DPI grafikler: `reports/figures/imputation/`
- Yöntem önerisi: [imputation_strategy_recommendation.json](configs/imputation_strategy_recommendation.json)

Reconstruction: her yöntem aynı 120.000 internal FIT kaydında bir defa öğrenildi;
30.000 evaluation kaydının üç frozen maskeli görünümüne uygulandı. Altı tahmin
dosyası truth açılmadan kilitlendi. A1 overall Macro NRMSE'yi %16,85994 azalttı.
Ayrı 150.000 academic TRAIN / 50.000 VALIDATION sabit LightGBM kontrolünde
Macro F1 B0=0,311848, A1=0,304160; dummy=0,231388.

Pilot A1 ve academic A1 10 turda yakınsamadı. Asıl reconstruction A1 5 turda
erken durma ölçütünü sağladı. R3 kategorik accuracy iki özellikte de sıfır:
FIT mode 'Calm'/'Clear', evaluation truth etiketleriyle örtüşmüyor. Sonuç sonrası
etiket standardizasyonu, tuning, mask değişimi veya yeniden fit yapılmadı.

```powershell
.\.venv\Scripts\python.exe src\10_imputation_evaluation.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_task10_imputation.py
```

Ana script tamamlanmış worker sonuçlarını, altı orijinal prediction lock'u ve
receipt-gated evaluation sonuçlarını doğrulayarak yeniden kullanır. Bu sürümün
deney sonuçlarını silip aynı benchmark üzerinde yeni parametrelerle denemeyin.
Rapor üretimindeki ilk modül eksikliği giderildi; kayıt
`data/interim/imputation_evaluation/resolved_execution_failure.json` içindedir.
Yöntem süreçlerinin orijinal ölçümleri korunmuştur; bütün controller çağrıları
boyunca toplam duvar saati NOT_MEASURED olarak bildirilir.

TEST ve academic injection truth içeriği açılmadı; ham CSV/full DuckDB erişilmedi.
29 base feature kullanıldı, 35 engineered feature compliance PENDING.
Geçici TRAIN-only one-hot encoding TASK11'in tamamlanması değildir.
İleride temporal CV yapılırsa her fold-train imputer/encoder'ını yeniden fit eder.
Joblib dosyaları yalnız güvenilir yerel proje artefact'ları olarak yüklenmelidir.
