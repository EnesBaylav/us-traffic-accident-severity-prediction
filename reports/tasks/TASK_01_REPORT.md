# TASK-01 — Project Initialization & Raw Dataset Validation

## 1. Executive Summary

Tam yerel CSV taraması 7,728,394 kayıt ve 46 sütun ölçtü. Hedef Severity, dört sınıflı trafik etki düzeyidir. Geçici 29 aday sütunda doğal eksiklik %2.6231. Görev çıktıları üretildi. Son durum COMPLETE_WITH_WARNINGS.

## 2. Project Initialization

Bağımsız .venv kuruldu. Seed 42, parça büyüklüğü 50.000. Mevcut iki analiz projesi incelendi ve yeni proje ayrı dizinde oluşturuldu. Klasörler kullanıcı yapısına göre kuruldu. Çalışan komut

~~~powershell
.\.venv\Scripts\python.exe src\01_validate_raw_dataset.py
~~~

## 3. Dataset Provenance

Yerel dosya C:\Users\Enes\Desktop\archive\US_Accidents_March23.csv, 3,058,183,727 bayt (2.848156 GiB). SHA-256

e3e9f962e3e2289db1bdce91623abbcf9ba4d7bfc1adb091c8aeee6c2639d204

Yerel ölçümler VERIFIED_LOCAL. Beklenen March 2023 sürümü dosya adı ve dönemle uyumlu, yayıncı checksum'u ile doğrulama PENDING. Yazar atfı 2019 birincil makaleden doğrulandı. API yöntemi ve CC BY-NC-SA 4.0 lisansı ikincil veri kartının beyanıdır. Kaggle sayfasının gövdesi okunamadı. İkincil kart eski 2021 kapsam cümlesi de içeriyor. Yerel CSV, dış kaynağın özgünlüğünü tek başına kanıtlamaz. Ölçülen başlangıç 2016-01-14T20:18:33, bitiş 2023-03-31T23:30:00. İkincil karttaki Şubat 2016 kapsam başlangıcıyla yerel başlangıç tarihi farklıdır.

[Kaynak 1](https://arxiv.org/abs/1906.05409)

[Kaynak 2](https://huggingface.co/datasets/yuvidhepe/us-accidents-updated/raw/main/README.md)

## 4. Dataset Shape and Schema

Shape [7728394, 46]. Gerçek sütunlar dataset_schema.csv içinde sıralıdır. Ham CSV alanları UTF-8 metin olarak korundu. Pandas uyumlu çıkarılmış tip ve mantıksal tipler bütün satırlarla denetlendi. Hedef hariç sütun sayıları

~~~json
{
  "identifier": 1,
  "categorical": 15,
  "datetime": 3,
  "numerical": 12,
  "free_text": 1,
  "boolean": 13
}
~~~

ID identifier ve Description free_text grubundadır. Severity ayrıca numerical biçimli TARGET'tır.

## 5. Missing Value Summary

Tüm ham hücreler 355,506,124, eksik hücreler 12,840,498, oran %3.611892. Aday hücreler 224,123,426, eksik hücreler 5,879,069, oran %2.623139.

Boş alan 12,840,498, pandas NA sözcüğü 0, yalnızca boşluk 0, belirsiz sentinel adayı 36. Boş alanlar ve NA sözcükleri toplamı pandas varsayılan eksikliği olarak tanımlandı. Belirsiz değerler ayrı sayıldı. Whitespace ve sentinel değerlerine dönüşüm uygulanmadı.

## 6. Target Class Distribution

Sınıf sayıları tam dosyadan hesaplandı

~~~text
Severity   count   percent
       1   67366  0.871669
       2 6156981 79.667017
       3 1299337 16.812510
       4  204710  2.648804
~~~

Eksik hedef 0, geçersiz hedef 0.

## 7. Academic Constraint Compliance

- minimum_20000_rows — PASS, ölçüm {"status": "PASS", "observed": 7728394}
- minimum_20_candidate_features — PASS, ölçüm {"status": "PASS", "observed": 29, "final_feature_set": "PENDING"}
- minimum_30_percent_categorical_preprocessing — PASS, ölçüm {"status": "PASS", "observed_percent": 68.96551724137932, "denominator": "Provisional CANDIDATE columns; categorical plus boolean numerator", "final_feature_set": "PENDING"}
- minimum_5_percent_missing — FAIL, ölçüm {"status": "FAIL", "raw_status": "FAIL", "observed_candidate_percent": 2.62313900198902, "observed_raw_percent": 3.6118922103294064, "final_feature_set": "PENDING"}
- minimum_3_classes — PASS, ölçüm {"status": "PASS", "observed": 4}

Koşullar geçici aday küme üzerinden değerlendirildi. Nihai özellik kümesi PENDING. Hava alanlarını ham olarak saymak, olay başlangıcında hepsinin mevcut olduğunu doğrulamaz.

## 8. Preliminary Leakage Assessment

Tüm sütunlar preliminary_feature_audit.csv içinde geçici karara sahiptir. ID kimlik, Severity hedef, Source ve Weather_Timestamp metadata olarak işaretlendi. End_Time, End_Lat, End_Lng, Distance(mi) ve Description POTENTIAL_LEAKAGE. Start_Time daha sonra türetilecek zaman özellikleri için REVIEW_REQUIRED. Hiçbir ham sütun kaldırılmadı.

Hava zamanı kaza sonrası 3,787,674, aynı an 44,274, öncesi 3,776,218, karşılaştırılamayan 120,228. Yayın gecikmesi ve ilk olay bildirim zamanı ayrıca incelenmeli. Source dağılımları sağlayıcı etkisini inceleme konusu yapar.

## 9. Temporal Split Feasibility

~~~text
     split    rows   percent start_inclusive end_exclusive        observed_min        observed_max  all_four_classes  severity_1_count  severity_1_percent  severity_2_count  severity_2_percent  severity_3_count  severity_3_percent  severity_4_count  severity_4_percent
     Train 4155556 53.769981      2016-01-01    2021-01-01 2016-01-14T20:18:33 2020-12-31T23:59:31              True             29340            0.706043           2929435           70.494418           1073295           25.827952            123486            2.971588
Validation 1563753 20.233867      2021-01-01    2022-01-01 2021-01-01T00:00:00 2021-12-31T23:58:36              True               151            0.009656           1384628           88.545186            148085            9.469846             30889            1.975312
      Test 2009085 25.996151      2022-01-01    2023-04-01 2022-01-01T00:02:00 2023-03-31T23:30:00              True             37875            1.885187           1842918           91.729220             77957            3.880224             50335            2.505369
~~~

Tarih aralıklarının üst sınırı hariçtir. Dönemler öneridir. Fiziksel split dosyaları oluşturulmadı. Test verisi gelecekteki fit/optimizasyondan ayrı tutulacak.

Yıllık en büyük ardışık sınıf payı değişimleri (mutlak yüzde puan)

~~~text
year  Severity
2021  2           9.309229
2020  3           9.201984
2019  3           7.837934
      2           7.787757
2020  2           7.126365
~~~

Kaynak bazında sınıf yüzdeleri

~~~text
Severity      1       2       3      4
Source                                
Source1   0.652  91.215   3.734  4.399
Source2   1.061  65.015  33.493  0.432
Source3   4.210  64.063  31.571  0.156
~~~

Kaynak içindeki ardışık yıllarda en büyük mutlak sınıf payı değişimleri

~~~text
Source   year  Severity
Source3  2022  2           27.306519
               1           24.232215
Source2  2022  2           15.500759
               1           15.373113
Source3  2019  3           12.359446
Source1  2019  2           12.355704
Source3  2019  2           12.303919
Source1  2021  2           11.768538
~~~

Bu farklar dönem veya kaynak değişimini gösterir, nedensellik kurmaz.

## 10. Computational Resource Assessment

~~~json
{
  "execution_seconds": 861.067,
  "peak_process_ram_bytes": 568471552,
  "peak_process_ram_mib": 542.14,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
~~~

RAM, Python sürecinin OS tepe çalışma kümesiyle ölçüldü. Tam tablo RAM'e yüklenmedi. describe için 20,000 gerçek satır, tüm dosyadaki seed 42 rastgele öncelik örneklemesiyle seçildi. Günlük, her 500.000 kayıtta ilerleme gösterir.

## 11. Generated Artifacts

- .gitignore
- README.md
- configs/project_config.json
- reports/tables/dataset_schema.csv
- reports/tables/describe_numeric.csv
- reports/tables/describe_output.txt
- reports/tables/missing_values_candidates.csv
- reports/tables/missing_values_raw.csv
- reports/tables/preliminary_feature_audit.csv
- reports/tables/raw_sample_head10.csv
- reports/tables/severity_distribution.csv
- reports/tables/source_distribution.csv
- reports/tables/source_year_severity_distribution.csv
- reports/tables/temporal_split_feasibility.csv
- reports/tables/variable_values.csv
- reports/tables/yearly_distribution.csv
- reports/tables/yearly_severity_distribution.csv
- reports/tasks/TASK_01_REPORT.md
- reports/tasks/TASK_01_RUN.log
- reports/tasks/TASK_01_SUMMARY.json
- reports/tasks/TASK_01_TERMINAL.txt
- requirements.txt
- src/01_validate_raw_dataset.py

## 12. Limitations and Risks

Aday sütunlar ve split dönemleri geçicidir. Zipcode metin/kod olarak korundu. Benzersiz değer sayacı 2.000 düzeyi aşan sütunlarda durduruldu. Bu sütunlarda benzersizlik NOT_MEASURED, değer örnekleri 20.000 satırlık örneklem kapsamındadır. Diğer sütunların frekansları tam dosyadan geldi. describe quantile ve standart sapması örneklem ölçümüdür. Tam dosyanın sayısal minimum/maksimumu variable_values.csv içindedir. Sütun tipleri şema anlamı ve tüm satırlardaki parse denetimine dayanır. Olay tekrarları, fiziksel geçerlilik sınırları ve model başarısı sonraki görevlerin kapsamındadır. Kaynak sürüm özgünlüğü ve birincil lisans teyidi bekliyor.

## 13. Final Task Status

COMPLETE_WITH_WARNINGS

TASK-01 tamamlandı.
