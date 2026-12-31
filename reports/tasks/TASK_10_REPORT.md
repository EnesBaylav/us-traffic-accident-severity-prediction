# TASK-10 — Baseline & Advanced Imputation Evaluation

## 1. Executive Summary

Gerçek CPU çalıştırmaları tamamlandı. B0 median/mode; A1 numeric IterativeImputer ve aynı mode stratejisidir. A1 genel Macro NRMSE'yi %16.8599, Macro NMAE'yi %17.7862 azalttı. Sabit sınıflandırma kontrolünde B0 Macro F1 bakımından önde. İki ölçüt farklı tercihler gösteriyor; evrensel kazanan ilan edilmedi. Durum: **COMPLETE_WITH_WARNINGS**.

## 2. Dataset Scope and Integrity

WORKING_DATASET_V1 LOCKED: TRAIN 150.000, VALIDATION 50.000, TEST 50.000; 29 temel özellik. Reconstruction yalnızca orijinal guarded TRAIN içindeki 120.000 FIT / 30.000 EVALUATION kaydını kullandı. Academic TRAIN deneyi ayrıdır: 902.620 eksik hücre (%20,749885), 150.000 kayıt. Ham CSV, full DuckDB, TEST içeriği ve academic injection truth açılmadı. Önceki raporlar, kaynaklar, üyelikler ve frozen maskeler korunmuştur. Veriler mevcut gerçek US Accidents kayıtlarıdır; bu görevde sentetik satır üretilmedi.

## 3. Baseline Imputation Method

MVI-B0 dokuz sayısal sütunun FIT observed median değerlerini kullanır; kategorik ve Boolean eksikler FIT mode ile doldurulur. Eşit frekans durumunda (type name, string value) sırasıyla deterministik seçim yapılır. Gözlenen değerler değiştirilmez; all-missing sütun açık failure üretir, sessiz sütun düşürülmez. Reconstruction ve academic TRAIN için ayrı öğrenilmiş joblib + JSON parametre kayıtları saklandı.

## 4. Advanced Imputation Method

MVI-A1 yalnızca Start_Lat, Start_Lng, Temperature(F), Wind_Chill(F), Humidity(%), Pressure(in), Visibility(mi), Wind_Speed(mph), Precipitation(in) üzerinde BayesianRidge IterativeImputer kullanır. Median initial_strategy, max_iter=10, tol=0.001, ascending, sample_posterior=False, random_state=42, add_indicator=False, skip_complete=False, n_nearest_features=None; keep_empty_features=True ile all-missing kontrolü ayrıca uygulanır. Bu MICE-style deterministic **single imputation** uygulamasıdır. Kategoriler sayısal regresyona verilmez. Kurulu sklearn 1.9.1 API imzası doğrulandı. [IterativeImputer API](https://scikit-learn.org/stable/modules/generated/sklearn.impute.IterativeImputer.html).

## 5. Experimental Methodology

20.000 kayıtlık deterministik pilot yalnızca fizibilite içindi; truth kapalıydı. Her iki asıl yöntem aynı 120.000 FIT kaydının tamamında bir kez fit edildi; üç senaryoya aynı frozen imputer uygulandı. ReconstructionInputReader.fit_features() ve evaluation_features(scenario) kullanıldı. R1/R2 maskeleri 10.242'şer, R3 1.389 satırda 12.501 hücredir. Altı prediction setinin key coverage, method/scenario kimliği, manifest/prediction SHA-256 receipt kayıtları truth açılmadan kilitlendi. Truth sadece receipt-gated evaluation modülünde açıldı. Hiçbir parametre truth sonrası değiştirilmedi. Normalizasyon yalnızca FIT observed **sample STD (ddof=1)** ile: NMAE=MAE/STD, NRMSE=RMSE/STD. STD sıfır/tanımsız veya relative improvement paydası sıfırsa NOT_ESTIMABLE; IQR kullanılmaz. Önce yedi sayısal özellik eşit ağırlıklı, sonra üç senaryo eşit ağırlıklı ortalanır. Karışık birimli ham hatalar havuzlanmaz.

| method_id | experiment_id | estimable_normalized_features | macro_NMAE | macro_NRMSE |
| --- | --- | --- | --- | --- |
| MVI-B0 | R1_MCAR_CELL | 7 | 0.702532 | 1.059783 |
| MVI-B0 | R2_MAR_CELL | 7 | 0.716975 | 1.076271 |
| MVI-B0 | R3_WEATHER_BLOCK | 7 | 0.696292 | 1.051395 |
| MVI-A1 | R1_MCAR_CELL | 7 | 0.528509 | 0.830640 |
| MVI-A1 | R2_MAR_CELL | 7 | 0.541454 | 0.849883 |
| MVI-A1 | R3_WEATHER_BLOCK | 7 | 0.669517 | 0.969523 |
| MVI-B0 | OVERALL_EQUAL_SCENARIO_WEIGHT | 7 | 0.705266 | 1.062483 |
| MVI-A1 | OVERALL_EQUAL_SCENARIO_WEIGHT | 7 | 0.579826 | 0.883349 |

## 6. MCAR Reconstruction Results

| method_id | feature | masked_cell_count | MAE | RMSE | median_absolute_error | mean_error_bias | NMAE | NRMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | Temperature(F) | 1475 | 15.672339 | 19.954306 | 12.700000 | 10.887119 | 0.831416 | 1.058573 |
| MVI-B0 | Wind_Chill(F) | 1461 | 17.648802 | 20.849813 | 15.900000 | -9.126694 | 0.655569 | 0.774472 |
| MVI-B0 | Humidity(%) | 1472 | 20.353940 | 24.250378 | 19.000000 | 1.943614 | 0.904445 | 1.077587 |
| MVI-B0 | Pressure(in) | 1479 | 0.784121 | 1.432710 | 0.385000 | 0.734337 | 1.244276 | 2.273485 |
| MVI-B0 | Visibility(mi) | 1473 | 1.351833 | 3.084206 | 0.000000 | 1.283944 | 0.471439 | 1.075588 |
| MVI-B0 | Wind_Speed(mph) | 1465 | 4.380205 | 5.509223 | 4.000000 | 0.814334 | 0.780240 | 0.981350 |
| MVI-B0 | Precipitation(in) | 1417 | 0.007615 | 0.044528 | 0.000000 | -0.007615 | 0.030342 | 0.177426 |
| MVI-A1 | Temperature(F) | 1475 | 2.653295 | 4.941925 | 1.548448 | 1.767851 | 0.140757 | 0.262168 |
| MVI-A1 | Wind_Chill(F) | 1461 | 2.938587 | 5.442650 | 1.829906 | -0.864728 | 0.109155 | 0.202169 |
| MVI-A1 | Humidity(%) | 1472 | 18.105206 | 23.527631 | 14.000000 | 9.291613 | 0.804521 | 1.045471 |
| MVI-A1 | Pressure(in) | 1479 | 0.753142 | 1.380222 | 0.378720 | 0.593933 | 1.195117 | 2.190194 |
| MVI-A1 | Visibility(mi) | 1473 | 1.812125 | 2.702077 | 1.181958 | 0.788492 | 0.631962 | 0.942324 |
| MVI-A1 | Wind_Speed(mph) | 1465 | 4.024801 | 5.540324 | 3.000000 | -1.461063 | 0.716932 | 0.986890 |
| MVI-A1 | Precipitation(in) | 1417 | 0.025377 | 0.046495 | 0.019252 | 0.016354 | 0.101119 | 0.185266 |

## 7. MAR Reconstruction Results

| method_id | feature | masked_cell_count | MAE | RMSE | median_absolute_error | mean_error_bias | NMAE | NRMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | Temperature(F) | 1475 | 16.900271 | 21.076345 | 13.700000 | 13.253220 | 0.896557 | 1.118097 |
| MVI-B0 | Wind_Chill(F) | 1461 | 17.231417 | 20.820622 | 14.900000 | -6.651677 | 0.640065 | 0.773387 |
| MVI-B0 | Humidity(%) | 1472 | 19.983696 | 23.848110 | 19.000000 | 1.673913 | 0.887993 | 1.059712 |
| MVI-B0 | Pressure(in) | 1479 | 0.796366 | 1.431614 | 0.435000 | 0.744784 | 1.263706 | 2.271744 |
| MVI-B0 | Visibility(mi) | 1473 | 1.464528 | 3.346636 | 0.000000 | 1.332824 | 0.510740 | 1.167108 |
| MVI-B0 | Wind_Speed(mph) | 1465 | 4.469625 | 5.780868 | 4.000000 | 0.703072 | 0.796168 | 1.029738 |
| MVI-B0 | Precipitation(in) | 1417 | 0.005921 | 0.028638 | 0.000000 | -0.005921 | 0.023593 | 0.114110 |
| MVI-A1 | Temperature(F) | 1475 | 3.029239 | 5.722360 | 1.674954 | 2.018888 | 0.160701 | 0.303570 |
| MVI-A1 | Wind_Chill(F) | 1461 | 3.244039 | 6.049110 | 1.856880 | -0.605701 | 0.120501 | 0.224696 |
| MVI-A1 | Humidity(%) | 1472 | 18.141101 | 23.712347 | 13.906730 | 9.030987 | 0.806116 | 1.053679 |
| MVI-A1 | Pressure(in) | 1479 | 0.768175 | 1.378972 | 0.431620 | 0.600704 | 1.218971 | 2.188210 |
| MVI-A1 | Visibility(mi) | 1473 | 1.897865 | 2.886830 | 1.202001 | 0.778831 | 0.661863 | 1.006755 |
| MVI-A1 | Wind_Speed(mph) | 1465 | 4.106574 | 5.818349 | 3.000000 | -1.516777 | 0.731498 | 1.036414 |
| MVI-A1 | Precipitation(in) | 1417 | 0.022719 | 0.034096 | 0.016481 | 0.016919 | 0.090526 | 0.135860 |

## 8. Weather Block Reconstruction Results

Dokuz weather sütunu aynı satırda kapalıdır; numeric-only A1 başlangıçta yalnızca latitude/longitude gözlemlerinden yararlanabilir. Mevsim, sağlayıcı ve tüm meteorolojik bağıntıları bildiği varsayılmaz. Bu sonuçlar gerçekten mevcut olmayan timestamp-masked weather değerlerinin doğruluğunu kanıtlamaz.

| method_id | feature | masked_cell_count | MAE | RMSE | median_absolute_error | mean_error_bias | NMAE | NRMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | Temperature(F) | 1389 | 15.742189 | 19.625871 | 13.300000 | 11.126926 | 0.835121 | 1.041150 |
| MVI-B0 | Wind_Chill(F) | 1389 | 17.050180 | 20.454664 | 15.100000 | -9.097120 | 0.633333 | 0.759794 |
| MVI-B0 | Humidity(%) | 1389 | 19.383729 | 23.485884 | 18.000000 | 1.760979 | 0.861333 | 1.043616 |
| MVI-B0 | Pressure(in) | 1389 | 0.783020 | 1.427428 | 0.385000 | 0.732250 | 1.242529 | 2.265102 |
| MVI-B0 | Visibility(mi) | 1389 | 1.395608 | 3.068365 | 0.000000 | 1.395608 | 0.486705 | 1.070064 |
| MVI-B0 | Wind_Speed(mph) | 1389 | 4.419726 | 5.603981 | 4.000000 | 0.928006 | 0.787280 | 0.998229 |
| MVI-B0 | Precipitation(in) | 1389 | 0.006962 | 0.045627 | 0.000000 | -0.006962 | 0.027740 | 0.181808 |
| MVI-A1 | Temperature(F) | 1389 | 12.323940 | 15.483663 | 10.218508 | 6.636864 | 0.653783 | 0.821406 |
| MVI-A1 | Wind_Chill(F) | 1389 | 12.969304 | 16.814624 | 10.214404 | 5.686939 | 0.481748 | 0.624584 |
| MVI-A1 | Humidity(%) | 1389 | 19.302957 | 22.905610 | 18.851297 | -0.717405 | 0.857744 | 1.017831 |
| MVI-A1 | Pressure(in) | 1389 | 0.734494 | 1.358454 | 0.346399 | 0.624196 | 1.165525 | 2.155652 |
| MVI-A1 | Visibility(mi) | 1389 | 1.793883 | 2.770266 | 0.905651 | 0.528969 | 0.625600 | 0.966104 |
| MVI-A1 | Wind_Speed(mph) | 1389 | 4.564848 | 5.689690 | 3.670451 | 1.478786 | 0.813130 | 1.013496 |
| MVI-A1 | Precipitation(in) | 1389 | 0.022357 | 0.047078 | 0.020619 | 0.011769 | 0.089085 | 0.187589 |

## 9. Categorical Reconstruction Results

B0 ve A1 tahminleri birebir aynı. İki özellikte de exact-label accuracy ve Macro F1 **0**. FIT mode Wind_Direction='Calm', Weather_Condition='Clear'; R3 truth içinde bunların hiçbiri yok. Truth 'CALM' ve 'Fair' gibi farklı literal kategoriler içeriyor. Bu bulgu zamanla değişen kategori sözlüğü ve mode transfer sorunudur; sonuç sonrası etiket birleştirme veya yeniden fit yapılmadı. Weather_Condition'da FIT'te görülmeyen bir truth kategorisi var. Gelecek aşamada yalnızca bağımsız gerekçeyle tanımlanmış kategori standardizasyonu değerlendirilebilir. Categorical puanlar numeric normalized hatalarla birleştirilmedi.

| method_id | feature | masked_cell_count | accuracy | macro_f1 | observed_truth_categories | predicted_categories | unseen_fit_category_count | distribution_total_variation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | Wind_Direction | 1389 | 0.000000 | 0.000000 | ["CALM", "E", "ENE", "ESE", "N", "NE", "NNE", "NNW", "NW", "S", "SE", "SSE", "SSW", "SW", "VAR", "W", "WNW", "WSW"] | ["Calm"] | 0 | 1.000000 |
| MVI-B0 | Weather_Condition | 1389 | 0.000000 | 0.000000 | ["Cloudy", "Cloudy / Windy", "Drizzle", "Fair", "Fair / Windy", "Fog", "Fog / Windy", "Haze", "Heavy Rain", "Heavy Rain / Windy", "Heavy T-Storm", "Light Drizzle", "Light Rain", "Light Rain / Windy", "Light Snow", "Light Snow / Windy", "Mist", "Mostly Cloudy", "Mostly Cloudy / Windy", "Partly Cloudy", "Partly Cloudy / Windy", "Rain", "Showers in the Vicinity", "Smoke", "Snow", "T-Storm", "T-Storm / Windy", "Thunder", "Wintry Mix"] | ["Clear"] | 1 | 1.000000 |
| MVI-A1 | Wind_Direction | 1389 | 0.000000 | 0.000000 | ["CALM", "E", "ENE", "ESE", "N", "NE", "NNE", "NNW", "NW", "S", "SE", "SSE", "SSW", "SW", "VAR", "W", "WNW", "WSW"] | ["Calm"] | 0 | 1.000000 |
| MVI-A1 | Weather_Condition | 1389 | 0.000000 | 0.000000 | ["Cloudy", "Cloudy / Windy", "Drizzle", "Fair", "Fair / Windy", "Fog", "Fog / Windy", "Haze", "Heavy Rain", "Heavy Rain / Windy", "Heavy T-Storm", "Light Drizzle", "Light Rain", "Light Rain / Windy", "Light Snow", "Light Snow / Windy", "Mist", "Mostly Cloudy", "Mostly Cloudy / Windy", "Partly Cloudy", "Partly Cloudy / Windy", "Rain", "Showers in the Vicinity", "Smoke", "Snow", "T-Storm", "T-Storm / Windy", "Thunder", "Wintry Mix"] | ["Clear"] | 1 | 1.000000 |

## 10. Distribution Preservation

Observed FIT, imputed-only ve completed FIT ayrı tutuldu. Tabloda mean, median, STD, Q05/Q1/Q3/Q95, zero ve observed dominant-value concentration yüzdeleri bulunur. B0 eksikleri tek bir median noktasında yoğunlaştırır; aşağıdaki measured oranlar bu etkiyi gösterir. Sıfır imputed hücreli sütunların imputed-only istatistikleri NOT_ESTIMABLE'dır. Dağılım benzerliği, bilinmeyen gerçek hücrelerin doğru tahmin edildiğini kanıtlamaz.

| method_id | scope | feature | value_group | count | mean | median | standard_deviation | Q05 | Q1 | Q3 | Q95 | zero_percentage | observed_dominant_value | dominant_value_percentage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MVI-B0 | INTERNAL_FIT | Visibility(mi) | OBSERVED_FIT | 58971 | 9.144818 | 10.000000 | 2.867461 | 3.000000 | 10.000000 | 10.000000 | 10.000000 | 0.018653 | 10.000000 | 79.564532 |
| MVI-B0 | INTERNAL_FIT | Visibility(mi) | IMPUTED_ONLY | 61029 | 10.000000 | 10.000000 | 0.000000 | 10.000000 | 10.000000 | 10.000000 | 10.000000 | 0.000000 | 10.000000 | 100.000000 |
| MVI-B0 | INTERNAL_FIT | Visibility(mi) | COMPLETED_FIT | 120000 | 9.579742 | 10.000000 | 2.055093 | 6.000000 | 10.000000 | 10.000000 | 10.000000 | 0.009167 | 10.000000 | 89.957500 |
| MVI-B0 | INTERNAL_FIT | Precipitation(in) | OBSERVED_FIT | 15876 | 0.027795 | 0.000000 | 0.250964 | 0.000000 | 0.000000 | 0.010000 | 0.120000 | 72.978080 | 0.000000 | 72.978080 |
| MVI-B0 | INTERNAL_FIT | Precipitation(in) | IMPUTED_ONLY | 104124 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 100.000000 | 0.000000 | 100.000000 |
| MVI-B0 | INTERNAL_FIT | Precipitation(in) | COMPLETED_FIT | 120000 | 0.003677 | 0.000000 | 0.091765 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 96.425000 | 0.000000 | 96.425000 |
| MVI-A1 | INTERNAL_FIT | Visibility(mi) | OBSERVED_FIT | 58971 | 9.144818 | 10.000000 | 2.867461 | 3.000000 | 10.000000 | 10.000000 | 10.000000 | 0.018653 | 10.000000 | 79.564532 |
| MVI-A1 | INTERNAL_FIT | Visibility(mi) | IMPUTED_ONLY | 61029 | 9.109449 | 9.125289 | 0.185048 | 8.868310 | 8.961014 | 9.250021 | 9.326885 | 0.001639 | 10.000000 | 0.000000 |
| MVI-A1 | INTERNAL_FIT | Visibility(mi) | COMPLETED_FIT | 120000 | 9.126830 | 9.284639 | 2.014535 | 6.000000 | 9.000000 | 10.000000 | 10.000000 | 0.010000 | 10.000000 | 39.100000 |
| MVI-A1 | INTERNAL_FIT | Precipitation(in) | OBSERVED_FIT | 15876 | 0.027795 | 0.000000 | 0.250964 | 0.000000 | 0.000000 | 0.010000 | 0.120000 | 72.978080 | 0.000000 | 72.978080 |
| MVI-A1 | INTERNAL_FIT | Precipitation(in) | IMPUTED_ONLY | 104124 | 0.020347 | 0.022126 | 0.013073 | 0.000621 | 0.009341 | 0.029420 | 0.034026 | 4.150820 | 0.000000 | 4.150820 |
| MVI-A1 | INTERNAL_FIT | Precipitation(in) | COMPLETED_FIT | 120000 | 0.021333 | 0.020294 | 0.092124 | 0.000000 | 0.007083 | 0.028920 | 0.037488 | 13.256667 | 0.000000 | 13.256667 |

## 11. Physical Validity

Tüm gözlenen hücreler korundu; invalid, nonfinite, fractional Boolean ve remaining missing sayıları sıfır. Sınırlar yalnızca doldurulan hücrelere uygulanır: lat [-90,90], lng [-180,180], humidity [0,100], pressure **>=1e-6 in**, visibility/wind speed/precipitation >=0. Temperature/Wind_Chill için yeni limit üretilmedi. Kategoriler ilgili FIT domain'indedir. raw_row_index=2638812, observed 703.1 mph **internal FIT içinde**; değer değişmedi ve reconstruction truth olmadı. Bu uç değer BayesianRidge katsayılarını ve ileride STD/scaling'i etkileyebilir. Ayrı sensitivity çalışması önerilir; ana sonuçlarda sessiz düzeltme yok.

| phase | method_id | scenario | rows | observed_values_modified | invalid_imputed_numeric_cells | nonfinite_imputed_numeric_cells | invalid_imputed_categories | fractional_boolean_predictions | remaining_missing_cells | imputed_numeric_cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RECONSTRUCTION | MVI-B0 | R1_MCAR_CELL | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117801 |
| RECONSTRUCTION | MVI-B0 | R2_MAR_CELL | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117801 |
| RECONSTRUCTION | MVI-B0 | R3_WEATHER_BLOCK | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117282 |
| RECONSTRUCTION | MVI-A1 | R1_MCAR_CELL | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117801 |
| RECONSTRUCTION | MVI-A1 | R2_MAR_CELL | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117801 |
| RECONSTRUCTION | MVI-A1 | R3_WEATHER_BLOCK | 30000 | 0 | 0 | 0 | 0 | 0 | 0 | 117282 |
| DOWNSTREAM | MVI-B0 | ACADEMIC_TRAIN | 150000 | 0 | 0 | 0 | 0 | 0 | 0 | 750221 |
| DOWNSTREAM | MVI-B0 | VALIDATION | 50000 | 0 | 0 | 0 | 0 | 0 | 0 | 179007 |
| DOWNSTREAM | MVI-A1 | ACADEMIC_TRAIN | 150000 | 0 | 0 | 0 | 0 | 0 | 0 | 750221 |
| DOWNSTREAM | MVI-A1 | VALIDATION | 50000 | 0 | 0 | 0 | 0 | 0 | 0 | 179007 |

## 12. Downstream Classification Results

Reconstruction değerlendirmesinden sonra yeni B0/A1 imputers 150.000 academic TRAIN kaydında fit edildi. 50.000 guarded VALIDATION yalnızca transform/scoring için kullanıldı. Severity metadata sadece bu aşamada yüklendi. Aynı 29 özellik, üyelik, hedefler, TRAIN-only OneHotEncoder kategorileri ve özellik sırası doğrulandı; unknown handling=ignore. Bu geçici encoding TASK11 tamamlanması değildir. Altı temporal özellik eklenmedi. Sabit LGBMClassifier: multiclass, 100 ağaç, learning_rate=0.1, num_leaves=31, seed=42, n_jobs=2, class_weight=None; oversampling ve threshold tuning yok. Sınıf olasılık sırası [1,2,3,4]. [LightGBM API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html).

| method_id | scope | accuracy | balanced_accuracy | macro_f1 | weighted_f1 | macro_precision | macro_recall | macro_ovr_roc_auc | macro_average_precision | probability_class_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D0_MAJORITY | VALIDATION_ONLY_FIXED_CONTROL | 0.861420 | 0.250000 | 0.231388 | 0.797289 | 0.215355 | 0.250000 | 0.500000 | 0.250000 | [1, 2, 3, 4] |
| MVI-B0 | VALIDATION_ONLY_FIXED_CONTROL | 0.788360 | 0.311280 | 0.311848 | 0.788776 | 0.357048 | 0.311280 | 0.736833 | 0.318873 | [1, 2, 3, 4] |
| MVI-A1 | VALIDATION_ONLY_FIXED_CONTROL | 0.789900 | 0.306633 | 0.304160 | 0.789757 | 0.349428 | 0.306633 | 0.740184 | 0.318001 | [1, 2, 3, 4] |

B0 Macro F1 önde; A1 accuracy ve AUC açısından az farkla önde. Majority dummy yüksek accuracy/weighted F1 üretebiliyor; bu çoğunluk sınıfının baskınlığını gösterir. Per-class metrikler [ayrı tabloda](../tables/imputation_downstream_per_class.csv). Bu bir sabit learner kontrolüdür; nihai classifier seçimi veya TEST sonucu değildir. No-Weather kontrolü sonraki görevlere bırakıldı.

## 13. Computational Performance

CPU; BLAS/OMP iki thread. Pilot 20.000 kayıtta 10 turda early stopping sağlanmadı; asıl reconstruction 120.000 FIT'te A1 **5 turda CONVERGED_NO_WARNING**. Academic TRAIN 150.000 fit'inde A1 **10 turda NOT_CONVERGED_MAX_ITER**; geçerli çıktı üretmesi convergence anlamına gelmez. Her yöntem ayrı child process ile ölçüldü; downstream process RAM encoder/classifier'ı da kapsar, imputation-phase RAM ayrıca tutulur. Repeated reconstruction satırlarında fit/process süresi aynı tek fit'i gösterir, toplanmamalıdır. Transform/10k downstream alanı validation transform'una aittir; total transform TRAIN+VALIDATION'dır.

| phase | method_id | scenario | fit_rows | fit_features | numeric_fit_features | fit_seconds | transform_seconds | transform_seconds_per_10000 | iterations | convergence_status | warnings | total_method_process_seconds | method_process_peak_ram_mib | resource_scope | imputation_phase_peak_ram_mib | encoder_fit_seconds | classifier_fit_seconds | classifier_predict_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RECONSTRUCTION | MVI-B0 | R1_MCAR_CELL | 120000 | 29 | 9 | 0.364000 | 0.055097 | 0.018366 | 0 | NOT_APPLICABLE_MEDIAN_MODE | [] | 2.850000 | 310.710000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| RECONSTRUCTION | MVI-B0 | R2_MAR_CELL | 120000 | 29 | 9 | 0.364000 | 0.045397 | 0.015132 | 0 | NOT_APPLICABLE_MEDIAN_MODE | [] | 2.850000 | 310.710000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| RECONSTRUCTION | MVI-B0 | R3_WEATHER_BLOCK | 120000 | 29 | 9 | 0.364000 | 0.052365 | 0.017455 | 0 | NOT_APPLICABLE_MEDIAN_MODE | [] | 2.850000 | 310.710000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| RECONSTRUCTION | MVI-A1 | R1_MCAR_CELL | 120000 | 29 | 9 | 2.597684 | 0.108702 | 0.036234 | 5 | CONVERGED_NO_WARNING | [] | 5.646000 | 311.660000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| RECONSTRUCTION | MVI-A1 | R2_MAR_CELL | 120000 | 29 | 9 | 2.597684 | 0.132680 | 0.044227 | 5 | CONVERGED_NO_WARNING | [] | 5.646000 | 311.660000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| RECONSTRUCTION | MVI-A1 | R3_WEATHER_BLOCK | 120000 | 29 | 9 | 2.597684 | 0.134983 | 0.044994 | 5 | CONVERGED_NO_WARNING | [] | 5.646000 | 311.660000 | This method-only reconstruction child process; includes data loading, fitting, transforms and artifact generation | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED | NOT_MEASURED |
| DOWNSTREAM | MVI-B0 | ACADEMIC_TRAIN_TO_VALIDATION | 150000 | 29 | 9 | 0.310192 | 0.373010 | 0.018298 | 0 | NOT_APPLICABLE_MEDIAN_MODE | [] | NOT_MEASURED | 465.470000 | Method-specific downstream child process, includes encoder and classifier; imputation-phase peak separately captured | 326.780000 | 0.883573 | 3.504068 | 1.113225 |
| DOWNSTREAM | MVI-A1 | ACADEMIC_TRAIN_TO_VALIDATION | 150000 | 29 | 9 | 5.666740 | 1.287287 | 0.064983 | 10 | NOT_CONVERGED_MAX_ITER | [{'category': 'ConvergenceWarning', 'message': '[IterativeImputer] Early stopping criterion not reached.'}] | NOT_MEASURED | 471.760000 | Method-specific downstream child process, includes encoder and classifier; imputation-phase peak separately captured | 349.770000 | 1.153296 | 3.981107 | 1.105410 |

Current successful parent invocation only; method-specific child fits/transforms retain their original measured times and RAM. Overall multi-invocation wall time NOT_MEASURED. Sunum modülü eksikliğine bağlı önceki controller kesintisi çözüldü; mevcut worker sonuçları, altı orijinal lock ve değerlendirme metrikleri yeniden kullanıldı; refit, truth reread veya parametre değişimi yapılmadı.

## 14. Method Comparison and Recommendation

| criterion | preferred | evidence |
| --- | --- | --- |
| Overall equal-scenario Macro NRMSE | MVI-A1 | {'MVI-B0': 1.0624829116077408, 'MVI-A1': 0.8833489646097927} |
| Fixed LightGBM validation Macro F1 | MVI-B0 | {'D0_MAJORITY': 0.2313878651781973, 'MVI-B0': 0.31184754763065714, 'MVI-A1': 0.3041596927091574} |
| Physical validity / observed preservation | BOTH_PASS | All imputed hard bounds, domains and original observed cells checked |
| Runtime, method-process RAM, convergence | SEE_MEASURED_COMPARISON | Pilot and final fits recorded separately; no unmeasured runtime claims |
| Preliminary preprocessing strategy | RETAIN_BOTH_UNTIL_NEXT_STAGES | Retain both as controlled alternatives until TASK11/12 and model validation; prefer measured reconstruction winner for reconstruction, downstream winner for this fixed learner. No automatic universal winner. |

Retain both as controlled alternatives until TASK11/12 and model validation; prefer measured reconstruction winner for reconstruction, downstream winner for this fixed learner. No automatic universal winner. Nihai preprocessing tercihi TASK11/12 ve sonraki model deneylerinde doğrulanacak. Temporal CV'de her fold-train imputer ve encoder'ını yeniden öğrenmelidir; full-TRAIN artefact fold'lara taşınmamalıdır. Dört fitted imputer, membership, parametreler, versiyonlar, feature order, kaynak manifest kimliği ve SHA-256 kayıtları sonuç manifestindedir. Joblib dosyaları yalnızca güvenilir yerel artefact olarak yüklenmelidir.

## 15. What We Learned

A1 tek-hücre kayıplarında ilişki bilgisinden daha çok yararlanırken bütün weather bloğu kapalı olduğunda kazanım daha sınırlı. Daha iyi reconstruction daha yüksek sınıflandırma Macro F1 sağlamadı. Mode kategori sözlüğü değişimini çözemedi; exact-label accuracy sıfır kaldı. Fiziksel geçerlilik doğruluk garantisi değildir. Pilot convergence davranışı büyük fit'in davranışını tek başına öngörmedi.

## 16. Presentation Materials

Sekiz İngilizce başlıklı 300 DPI PNG [imputation figures](../figures/imputation/) klasöründe; yedi sorunun EN/TR cevapları ve 'Imputation: What We Learned' slayt metni [sunum notlarında](TASK_10_PRESENTATION_NOTES.md). On CSV tablo reports/tables/imputation_*.csv yolundadır.

## 17. Validation Results

21 kritik kontrol PASS, 0 FAIL. TASK09 backward compatibility fixture'ları ve TASK10 beş fixture geçti. Detaylı check listesi:

| check | status |
| --- | --- |
| WORKING_DATASET_V1 locked and frozen experiments ready | PASS |
| TRAIN/academic sources, memberships and frozen masks checksum verified; no truth read | PASS |
| Installed IterativeImputer and LightGBM support requested fixed APIs | PASS |
| Imputation, bounds, observed preservation, batch equivalence, metric and method gate fixtures pass | PASS |
| Method-specific receipt extension remains backward compatible with TASK09 fixtures | PASS |
| 20000 internal-FIT pilot finite/valid and feasible before full fit | PASS |
| Both methods use full identical 120000 internal FIT membership | PASS |
| Exactly approved nine numerical predictors and 29 features; no target or metadata | PASS |
| FIT-only observed STD identical for B0 and A1 normalization | PASS |
| All six prediction sets locked before any production truth access | PASS |
| All six frozen mask truth sets fully evaluated via receipt gate | PASS |
| Categorical predictions identical across methods | PASS |
| Downstream imputers fit separately on same full 150000 academic TRAIN membership | PASS |
| Temporary TRAIN-only encoder policy/categories/feature order identical | PASS |
| Classifier parameters fixed and equal; no class weighting/tuning | PASS |
| Every observed cell preserved; no invalid, nonfinite, missing or fractional output | PASS |
| All protected prior reports/configs/frozen source manifests preserved | PASS |
| Original guarded/academic files, memberships and masks remain byte-identical | PASS |
| All other source file stats unchanged including unread academic truth and TEST | PASS |
| All ten requested tables and eight figures exist | PASS |
| New fitted/prediction/receipt artifacts checksum indexed | PASS |

## 18. Limitations and Risks

Reconstruction covers eligible observed weather only; it cannot validate unavailable historical weather.

Pilot convergence differs from full fits and is reported as measured, not silently relabeled.

703.1 mph is preserved and excluded from truth; sensitivity may be evaluated separately later.

Downstream results describe one fixed learner and validation period, not a final model selection or TEST result.

35-feature engineered compliance remains PENDING; temporary encoding is not TASK11 completion.

Temporal evaluation dönemi ve mode kategori uyuşmazlığı taşınabilirliği sınırlar. MCAR/MAR injected maskeleri gerçek kayıp mekanizmasının tamamını temsil etmez. Reconstruction yalnızca önceden bilinen eligible weather hücrelerinde ölçülebilir. Hyperparameter tuning, synthetic data, SMOTENC, CTGAN, TabNet ve TEST skoru bu görevde yapılmadı. Academic 35-feature compliance PENDING; 29 base feature ile bu görevin kapsamı korunmuştur.

## 19. Final Task Status

**COMPLETE_WITH_WARNINGS — READY_FOR_TASK11**. Uyarılar: pilot ve academic A1 max_iter sınırında convergence sağlamadı; R3 categorical exact-label accuracy sıfır. Kritik kontroller geçti. TASK11'e başlanmadı.
