# TASK-02 — Attribute Description & Variable Analysis

## 1. Executive Summary

46 attribute için çift dilli sözlük, değişken tabloları ve dört 300 DPI grafik üretildi. TASK-01 artefact’ları kullanıldı.

## 2. Attribute Data Dictionary

Birincil alan dokümantasyonu erişilebilir olmadığından 46 açıklama INFERRED olarak işaretlendi. Yerel değer ve tip ölçümlerinin kanıtı VERIFIED_TASK01_ARTIFACT. Açıklamalardaki yakınlık mesafesi, istasyon atama yöntemi ve zaman damgası anlamı ayrıca doğrulanmalıdır.

| attribute_name | description_en | logical_data_type | model_role |
| --- | --- | --- | --- |
| ID | Record identifier | identifier | IDENTIFIER |
| Source | Traffic data provider label | categorical | METADATA |
| Severity | Reported traffic impact level (1–4) | numerical | TARGET |
| Start_Time | Recorded accident start time | datetime | REVIEW_REQUIRED |
| End_Time | Recorded accident end time | datetime | POTENTIAL_LEAKAGE |
| Start_Lat | Latitude of the accident start point | numerical | CANDIDATE |
| Start_Lng | Longitude of the accident start point | numerical | CANDIDATE |
| End_Lat | Latitude of the reported end point | numerical | POTENTIAL_LEAKAGE |
| End_Lng | Longitude of the reported end point | numerical | POTENTIAL_LEAKAGE |
| Distance(mi) | Reported length of affected road | numerical | POTENTIAL_LEAKAGE |
| Description | Text describing the reported traffic incident | free_text | POTENTIAL_LEAKAGE |
| Street | Street name associated with the location | categorical | REVIEW_REQUIRED |
| City | City associated with the location | categorical | REVIEW_REQUIRED |
| County | County associated with the location | categorical | REVIEW_REQUIRED |
| State | US state code associated with the location | categorical | CANDIDATE |
| Zipcode | Postal code associated with the location | categorical | REVIEW_REQUIRED |
| Country | Country code associated with the location | categorical | REVIEW_REQUIRED |
| Timezone | Time zone label for the recorded location | categorical | CANDIDATE |
| Airport_Code | Airport or station code linked to weather data | categorical | REVIEW_REQUIRED |
| Weather_Timestamp | Timestamp associated with the weather observation | datetime | METADATA |
| Temperature(F) | Recorded air temperature | numerical | CANDIDATE |
| Wind_Chill(F) | Recorded wind chill temperature | numerical | CANDIDATE |
| Humidity(%) | Recorded relative humidity | numerical | CANDIDATE |
| Pressure(in) | Recorded atmospheric pressure | numerical | CANDIDATE |
| Visibility(mi) | Recorded visibility distance | numerical | CANDIDATE |
| Wind_Direction | Recorded wind direction category | categorical | CANDIDATE |
| Wind_Speed(mph) | Recorded wind speed | numerical | CANDIDATE |
| Precipitation(in) | Recorded precipitation amount | numerical | CANDIDATE |
| Weather_Condition | Recorded weather condition category | categorical | CANDIDATE |
| Amenity | Indicator of a nearby amenity | boolean | CANDIDATE |
| Bump | Indicator of a nearby road bump | boolean | CANDIDATE |
| Crossing | Indicator of a nearby crossing | boolean | CANDIDATE |
| Give_Way | Indicator of a nearby yield sign | boolean | CANDIDATE |
| Junction | Indicator of a nearby junction | boolean | CANDIDATE |
| No_Exit | Indicator of a nearby no-exit road | boolean | CANDIDATE |
| Railway | Indicator of a nearby railway feature | boolean | CANDIDATE |
| Roundabout | Indicator of a nearby roundabout | boolean | CANDIDATE |
| Station | Indicator of a nearby transport station | boolean | CANDIDATE |
| Stop | Indicator of a nearby stop sign | boolean | CANDIDATE |
| Traffic_Calming | Indicator of a nearby traffic-calming feature | boolean | CANDIDATE |
| Traffic_Signal | Indicator of a nearby traffic signal | boolean | CANDIDATE |
| Turning_Loop | Indicator of a nearby turning loop | boolean | REVIEW_REQUIRED |
| Sunrise_Sunset | Day or night label using sunrise and sunset | categorical | CANDIDATE |
| Civil_Twilight | Day or night label using civil twilight | categorical | CANDIDATE |
| Nautical_Twilight | Day or night label using nautical twilight | categorical | CANDIDATE |
| Astronomical_Twilight | Day or night label using astronomical twilight | categorical | CANDIDATE |

## 3. Feature Group Analysis

| feature_group | column_count | candidate_count | numerical_count | categorical_count | boolean_count | missing_count | missing_percentage | leakage_suspected_count | scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Identifier | 1 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0 | FULL_DATASET |
| Source Metadata | 1 | 0 | 0 | 1 | 0 | 0 | 0.0 | 1 | FULL_DATASET |
| Target | 1 | 0 | 1 | 0 | 0 | 0 | 0.0 | 1 | FULL_DATASET |
| Temporal | 2 | 1 | 0 | 1 | 0 | 7808 | 0.05051502291420442 | 0 | FULL_DATASET |
| Accident Outcome | 4 | 0 | 3 | 0 | 0 | 6805524 | 22.014677305530746 | 4 | FULL_DATASET |
| Geospatial | 2 | 2 | 2 | 0 | 0 | 0 | 0.0 | 0 | FULL_DATASET |
| Accident Description | 1 | 0 | 0 | 0 | 0 | 5 | 6.469649451102002e-05 | 1 | FULL_DATASET |
| Address and Location | 6 | 1 | 0 | 6 | 0 | 13037 | 0.028114939964672264 | 0 | FULL_DATASET |
| Weather | 11 | 9 | 7 | 3 | 0 | 5921140 | 6.965036391072382 | 11 | FULL_DATASET |
| Points of Interest | 2 | 2 | 0 | 0 | 2 | 0 | 0.0 | 0 | FULL_DATASET |
| Road Infrastructure | 11 | 10 | 0 | 0 | 11 | 0 | 0.0 | 0 | FULL_DATASET |
| Daylight and Twilight | 4 | 4 | 0 | 4 | 0 | 92984 | 0.30078694228063424 | 0 | FULL_DATASET |

## 4. Variable Value Analysis

Minimum ve maksimum tam veri ölçümüdür. Ortalama, standart sapma ve çeyrekler TASK-01’in seed 42 ile seçilen 20.000 satırlık örnekleminden geldi. Her istatistiğin kapsamı CSV’de ayrı sütundur. Sayısal hedef Severity de tanımlayıcı istatistiklere dahildir. Kategorik frekanslar mevcut en sık beş değerle sınırlıdır. Boolean frekansları tam veri üzerinden hesaplandı.

| attribute_name | minimum | maximum | mean | standard_deviation | median | missing_percentage |
| --- | --- | --- | --- | --- | --- | --- |
| Severity | 1.0 | 4.0 | 2.21165 | 0.4919007784287304 | 2.0 | 0.0 |
| Start_Lat | 24.5548 | 49.002201 | 36.188700503683584 | 5.08701929246787 | 35.812126500000005 | 0.0 |
| Start_Lng | -124.623833 | -67.113167 | -94.6603156517804 | 17.388957977635197 | -87.71128949999999 | 0.0 |
| End_Lat | 24.566013 | 49.075 | 36.256347985002826 | 5.279407415547581 | 36.1666875 | 44.02935461106149 |
| End_Lng | -124.545748 | -67.10924200000001 | -95.73727078791946 | 18.131673629261403 | -87.94574400000002 | 44.02935461106149 |
| Distance(mi) | 0.0 | 441.75 | 0.5655043002173856 | 1.69931825439646 | 0.03 | 0.0 |
| Temperature(F) | -89.0 | 207.0 | 61.47965460862456 | 19.01407071647296 | 63.0 | 2.1201429430228327 |
| Wind_Chill(F) | -89.0 | 207.0 | 58.02180476577308 | 22.50383020782029 | 62.0 | 25.86590435218494 |
| Humidity(%) | 1.0 | 100.0 | 64.87086211307239 | 22.683932392398816 | 67.0 | 2.253301268025414 |
| Pressure(in) | 0.0 | 58.63 | 29.54219175289261 | 0.996166250801894 | 29.86 | 1.820287630263157 |
| Visibility(mi) | 0.0 | 140.0 | 9.091255890186437 | 2.5751147232725957 | 10.0 | 2.291523956982524 |
| Wind_Speed(mph) | 0.0 | 1087.0 | 7.710365326415911 | 5.307461776816731 | 7.0 | 7.391354529802699 |
| Precipitation(in) | 0.0 | 36.47 | 0.0076859388156048 | 0.0958097173990381 | 0.0 | 28.512857910712107 |

| attribute_name | true_count | false_count | true_percentage | missing_count |
| --- | --- | --- | --- | --- |
| Amenity | 96334 | 7632060 | 1.2464944204449204 | 0 |
| Bump | 3514 | 7724880 | 0.045468696342344864 | 0 |
| Crossing | 873763 | 6854631 | 11.305880626686477 | 0 |
| Give_Way | 36582 | 7691812 | 0.4733454324404268 | 0 |
| Junction | 571342 | 7157052 | 7.392764913383039 | 0 |
| No_Exit | 19545 | 7708849 | 0.2528985970435772 | 0 |
| Railway | 66979 | 7661415 | 0.8666613011707218 | 0 |
| Roundabout | 249 | 7728145 | 0.003221885426648797 | 0 |
| Station | 201901 | 7526493 | 2.6124573876538904 | 0 |
| Stop | 214371 | 7514023 | 2.7738104449643743 | 0 |
| Traffic_Calming | 7598 | 7720796 | 0.09831279305894602 | 0 |
| Traffic_Signal | 1143772 | 6584622 | 14.799607783971677 | 0 |
| Turning_Loop | 0 | 7728394 | 0.0 | 0 |

## 5. Preliminary Preprocessing Plan

Aday nominal kategoriler için OneHotEncoder ve ikili göstergeler için Boolean to Integer önerilir. Nominal alanlarda ordinal encoding yapay sıralama oluşturabilir. Zipcode nominal posta kodudur. Sayısal alanlarda medyan ve IterativeImputer karşılaştırması, ölçeğe duyarlı modeller için RobustScaler/StandardScaler düşünülebilir. Start_Time daha sonraki bir kararla saat/gün döngüsel özelliklerine ayrılabilir. Bütün yöntemler öneridir, nihai özellik seçimi bekliyor.

## 6. Leakage and Prediction-Time Availability

Hedef Severity model girdilerinden ayrıdır. End_Time, bitiş koordinatları, Distance ve Description olay sonrası veya güncellenmiş bilgi içerebilir. Source sağlayıcının etiketleme davranışına duyarlı olabilir.

Hava zaman karşılaştırmaları

| future | equal | past | not_comparable |
| --- | --- | --- | --- |
| 3787674 | 44274 | 3776218 | 120228 |

Kaza sonrasına ait hava bilgisi girdi olursa gelecek bilgisi sızıntısı oluşur. Önceki ölçümlerde de yayın/erişim zamanı doğrulanmalıdır.

## 7. Temporal Sampling Feasibility

| plan | split | population_class_count | planned_sample_rows | expected_sample_class_count | expected_count_std | probability_zero_class |
| --- | --- | --- | --- | --- | --- | --- |
| A_CURRENT | Train | 29340 | 150000 | 1059.0640578541113 | 31.837533211448967 | 0.0 |
| A_CURRENT | Validation | 151 | 50000 | 4.828128227411874 | 2.1617825053941035 | 0.007392853680790668 |
| A_CURRENT | Test | 37875 | 50000 | 942.5932700707039 | 30.03011883306532 | 0.0 |
| B_ALTERNATIVE | Train | 969 | 150000 | 48.83017546948022 | 6.808408732074895 | 1.724676459458361e-22 |
| B_ALTERNATIVE | Validation | 28522 | 50000 | 519.9685269733901 | 22.476225006227683 | 7.805375076274751e-230 |
| B_ALTERNATIVE | Test | 37875 | 50000 | 942.5932700707039 | 30.03011883306532 | 0.0 |

Beklenen sayılar n × K/N formülünden gelir. Sonuçlar örneklem ölçümü değildir. Standart sapma sonlu evrenden yerine koymadan örnekleme düzeltmesini içerir. A planı 2016–2020 / 2021 / 2022–Mart 2023, B planı 2016–2019 / 2020–2021 / 2022–Mart 2023 dönemleridir. B planı validation Severity 1 beklentisini yaklaşık 520’ye çıkarır, eğitimde yaklaşık 49 bırakır. Bu nedenle B yalnızca tartışma için önerilir. Nadir sınıfın hem eğitim hem validation yeterliliği çözülmelidir. Doğal dağılım için tarih sınırları belirlendikten sonra her dönem içinde seed 42 ile eşit olasılıklı yerine koymadan örnekleme uygundur. Yıl/kaynak oranlarını koruyan oransal tabakalama da değerlendirilebilir. Nadir sınıfı sabit sayıya zorlamak doğal dağılımı değiştirir. Test metrikleri split seçimine temel alınmaz.

## 8. Academic Constraint Review

TASK-01’deki 4 PASS ve 1 FAIL durumu sürüyor. Ham eksiklik %3,611892 ve aday eksikliği %2,623139. 250.000 hedef büyüklük plan olarak kaydedildi. Planlanan sayılar örnekleme veya sınır onayı anlamına gelmez.

## 9. Presentation Materials

Başlık ve grafik etiketleri İngilizce. Feature type grafiği ham 46 sütunu, role grafiği geçici rolleri gösterir. Zaman grafiğinde her yıl kendi paydasını kullanır. 2023’te Severity 1 ve 3 için kayıt bulunmadığından payları sıfırdır. Dataset examples gerçek ilk 10 kayıttan seçilmiştir. TASK-01 terminal ve describe çıktıları kaynak olarak korunur.

## 10. Generated Artifacts

- reports/tables/attribute_dictionary.csv
- reports/tables/attribute_dictionary.md
- reports/tables/feature_group_summary.csv
- reports/tables/variable_value_summary.csv
- reports/tables/numerical_variable_summary.csv
- reports/tables/categorical_variable_summary.csv
- reports/tables/boolean_variable_summary.csv
- reports/tables/preprocessing_plan.csv
- reports/tables/attribute_leakage_review.csv
- reports/tables/temporal_sampling_feasibility.csv
- reports/tables/presentation_dataset_examples.csv
- reports/figures/feature_type_distribution.png
- reports/figures/feature_group_distribution.png
- reports/figures/feature_role_distribution.png
- reports/figures/temporal_class_distribution_shift.png
- reports/tasks/TASK_02_REPORT.md
- reports/tasks/TASK_02_SUMMARY.json
- reports/tasks/TASK_02_TERMINAL.txt
- src/02_attribute_analysis.py

## 11. Limitations and Risks

2.000 benzersiz değer sınırını aşan sütunların tam cardinality değeri NOT_MEASURED. Örneklem frekanslarının paydası 20.000, tam veri frekanslarının paydası 7.728.394 olarak etiketlendi. Açıklamalar INFERRED, birincil alan tanımları teyit bekliyor. Tam CSV yeniden okunmadı. Ham dosyanın değişmeme kontrolü bu görevde boyut ve mtime üzerinden yapıldı, checksum TASK-01’den alındı.

Kaynak denemeleri [Kaggle](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) ve [yazar sitesi](https://smoosavi.org/datasets/us_accidents). İkincil şema [Hugging Face](https://huggingface.co/datasets/yuvidhepe/us-accidents-updated/viewer) üzerinden karşılaştırıldı. Bu şema açıklama doğrulaması yerine geçmez.

Kaynak kullanımı

~~~json
{
  "execution_seconds": 1.044,
  "peak_process_ram_bytes": 176013312,
  "peak_process_ram_mib": 167.86,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "This Python process, from validator startup through artifact generation"
}
~~~

## 12. Final Task Status

COMPLETE_WITH_WARNINGS
