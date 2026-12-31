# TASK-03 — Exploratory Data Analysis

## 1. Executive Summary

5,719,309 geliştirme kaydından 100,000 gerçek kayıt seçildi. 2020 içindeki 12 ay başlangıcı karşılaştırıldı.

## 2. EDA Methodology and Sampling

Tek CSV geçişi, 100.000 satırlık parçalar ve seed 42 ile eşit olasılıklı rastgele öncelik örneklemesi kullanıldı. Örneklem 2016–2021 dönemiyle sınırlıdır. Bu geçici EDA örneği RAM’de tutuldu. Tüm tablolarda kapsam belirtildi. Matrislerin kapsamı DEVELOPMENT_EDA_SAMPLE, sütun/indeksleri özellik adıdır.

## 3. Target Distribution and Class Imbalance

Tam veri tanıtım sayımları TASK-01’den alındı. En büyük sınıf 2, en küçük sınıf 1. Oran 91.396, çoğunluk doğruluk tabanı %79.667. Örneklem ve geliştirme payları eda_sample_summary.csv içinde ayrı karşılaştırıldı. Severity trafik etki düzeyidir.

## 4. Temporal Distribution

Aylık, kaynak-ay-sınıf, saat, hafta günü, ay ve hafta sonu sayımları geliştirme döneminin tamamına aittir. Zaman damgalarının yerel saat/UTC anlamı doğrulanmadı. Saat dilimi dönüşümü uygulanmadı. Sağlayıcı kapsamı dönemler arasında değişebilir.

## 5. Temporal Split Candidate Evaluation

~~~text
  boundary  expected_test_severity_1  train_population  train_duration_days                                                                        train_source_proportions  train_expected_severity_1  validation_population  validation_duration_days                                                                    validation_source_proportions  validation_expected_severity_1  source_total_variation_distance  diagnostic_reference_met  diagnostic_balance_score  rank
2020-05-01                 942.59327           3328427                 1582  {"Source1": 0.2744771028476815, "Source2": 0.7088606720231508, "Source3": 0.01666222512916762}                 665.990271                2390882                       610  {"Source1": 0.6855846503507911, "Source2": 0.3038924547510082, "Source3": 0.010522894898200748}                      307.689798                         0.411108                      True                  3.076898     1
2020-06-01                 942.59327           3416132                 1613 {"Source1": 0.2846912824211711, "Source2": 0.6981706210415757, "Source3": 0.017138096537253244}                 982.646455                2303177                       579 {"Source1": 0.6860896926289208, "Source2": 0.30432702306422826, "Source3": 0.009583284306850928}                      154.395429                         0.401398                      True                  1.543954     2
2020-04-01                 942.59327           3240582                 1552  {"Source1": 0.2632573408110025, "Source2": 0.7206328986583275, "Source3": 0.01610976053067011}                 265.461574                2478727                       640  {"Source1": 0.6856834173347851, "Source2": 0.3028538439287586, "Source3": 0.011462738736456254}                      479.197588                         0.422426                      True                  1.327308     3
~~~

Sıralama yalnız geliştirme dağılımında min(beklenen train Severity 1 / 200, beklenen validation Severity 1 / 100) ölçütünü en yükseğe çıkarır. 200/100 tanısal referanslardır, yeterlilik garantisi değildir. Tarihler öneridir. Test Severity 1 beklentisi TASK-02 sabit planından alındı. A/B planları TASK-02’den yeniden kullanıldı.

~~~text
         plan      split  expected_sample_class_count
    A_CURRENT      Train                  1059.064058
    A_CURRENT Validation                     4.828128
    A_CURRENT       Test                   942.593270
B_ALTERNATIVE      Train                    48.830175
B_ALTERNATIVE Validation                   519.968527
B_ALTERNATIVE       Test                   942.593270
~~~

## 6. Numerical Feature Distribution

~~~text
   count       mean       std         min         25%        50%        75%       max         attribute  skewness    kurtosis  zero_percentage  missing_percentage                  scope   rows
100000.0  36.267159  5.055746   24.601611   33.431706  35.807102  40.112561  49.00056         Start_Lat -0.038963   -0.545112            0.000               0.000 DEVELOPMENT_EDA_SAMPLE 100000
100000.0 -95.058728 17.365957 -124.493149 -117.290544 -88.082971 -80.700151 -68.36876         Start_Lng -0.454162   -1.375305            0.000               0.000 DEVELOPMENT_EDA_SAMPLE 100000
 97945.0  61.822417 18.670744  -89.000000   50.000000  64.000000  76.000000 127.40000    Temperature(F) -0.506016    0.033711            0.035               2.055 DEVELOPMENT_EDA_SAMPLE 100000
 66006.0  57.482932 22.341195  -89.000000   41.000000  61.000000  75.000000 119.00000     Wind_Chill(F) -0.604566    0.005815            0.025              33.994 DEVELOPMENT_EDA_SAMPLE 100000
 97792.0  65.549012 22.700977    1.000000   49.000000  68.000000  85.000000 100.00000       Humidity(%) -0.428255   -0.680768            0.000               2.208 DEVELOPMENT_EDA_SAMPLE 100000
 98236.0  29.605692  0.942275    3.010000   29.460000  29.890000  30.050000  52.76000      Pressure(in) -3.793014   27.723209            0.000               1.764 DEVELOPMENT_EDA_SAMPLE 100000
 97775.0   9.095190  2.735624    0.000000   10.000000  10.000000  10.000000  80.00000    Visibility(mi)  2.595400   71.612608            0.071               2.225 DEVELOPMENT_EDA_SAMPLE 100000
 90907.0   7.664591  5.153670    0.000000    4.600000   7.000000  10.400000 116.00000   Wind_Speed(mph)  0.930124    3.937100           11.259               9.093 DEVELOPMENT_EDA_SAMPLE 100000
 62844.0   0.009389  0.110883    0.000000    0.000000   0.000000   0.000000  10.80000 Precipitation(in) 74.052236 6671.668624           55.969              37.156 DEVELOPMENT_EDA_SAMPLE 100000
~~~

Merkezi görünümler %1–%99 eksen aralığını gösterir, tam aralıklar ayrı çizilir. Sayısal gözlemler değiştirilmedi. IQR eşikleri hesaplanmadı. TASK-02’nin tam veri uçları (207 °F, 58,63 inHg, 1087 mph vb.) inceleme gerektirir. Distance yalnız mevcut veri tanıtımında kaldı.

## 7. Categorical and Boolean Analysis

Kategori frekansları, kardinaliteler, eksikler ve <100 gözlemli nadir kategoriler örneklemden hesaplandı. Bu nadirlik tanımı yalnız EDA içindir. Turning_Loop tam veride sabittir. Roundabout, Bump ve Traffic_Calming tam veri seyrekliği TASK-02’den bilinir. Örneklemde tek değerli olmak tam veri sabitliği anlamına gelmez.

## 8. Weather Availability Analysis

~~~text
       group  count  percentage                  scope
 AFTER_START  49111      49.111 DEVELOPMENT_EDA_SAMPLE
BEFORE_START  49007      49.007 DEVELOPMENT_EDA_SAMPLE
     UNKNOWN   1459       1.459 DEVELOPMENT_EDA_SAMPLE
    AT_START    423       0.423 DEVELOPMENT_EDA_SAMPLE
~~~

Zaman farkı hava zamanı eksi kaza başlangıcıdır. Hava-hedef ilişkileri yalnız BEFORE_START ve AT_START gözlemlerini kullanır. Ölçüm öncesinde olsa bile yayın ve erişim zamanı doğrulanmış değildir. Nihai politika daha sonraki görevde belirlenecek.

## 9. Feature Correlation Analysis

Pearson, Spearman ve pairwise geçerli gözlem sayıları aday sayısal sütunlar için üretildi. Boolean korelasyon ayrı tutuldu. Zaman koşullu sayısal korelasyonlar ve sayımları ayrı dosyalardadır. Eksikler çift bazında dışarıda bırakıldı, doldurulmadı.

## 10. Feature-Target Relationships

~~~text
            attribute                metric    value  n_complete  smallest_class_n     analysis_condition                                                                             interpretation                  scope
                State cramers_v_uncorrected 0.157817      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Traffic_Signal cramers_v_uncorrected 0.152195      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
             Crossing cramers_v_uncorrected 0.145907      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
    Weather_Condition cramers_v_uncorrected 0.114359       49053               239 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Wind_Direction cramers_v_uncorrected 0.091837       49114               236 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
                 Stop cramers_v_uncorrected 0.070414      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
Astronomical_Twilight cramers_v_uncorrected 0.065661       99875               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
             Timezone cramers_v_uncorrected 0.062770       99897               493             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
    Nautical_Twilight cramers_v_uncorrected 0.059011       99875               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
              Station cramers_v_uncorrected 0.057689      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Civil_Twilight cramers_v_uncorrected 0.055336       99875               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
             Junction cramers_v_uncorrected 0.053232      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Sunrise_Sunset cramers_v_uncorrected 0.050724       99875               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
              Amenity cramers_v_uncorrected 0.047904      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
              No_Exit cramers_v_uncorrected 0.027884      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
              Railway cramers_v_uncorrected 0.017211      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
             Give_Way cramers_v_uncorrected 0.013459      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
      Traffic_Calming cramers_v_uncorrected 0.007198      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
                 Bump cramers_v_uncorrected 0.004624      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
           Roundabout cramers_v_uncorrected 0.004025      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
         Pressure(in)           eta_squared 0.006026       49276               239 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
        Wind_Chill(F)           eta_squared 0.005819       33106               231 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
            Start_Lat           eta_squared 0.005132      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
            Start_Lng           eta_squared 0.004796      100000               494             ALL_SAMPLE Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
      Wind_Speed(mph)           eta_squared 0.004268       45537               235 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
          Humidity(%)           eta_squared 0.003216       49064               239 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Temperature(F)           eta_squared 0.002472       49133               239 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
    Precipitation(in)           eta_squared 0.001415       31591               222 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
       Visibility(mi)           eta_squared 0.000264       49046               239 TIMESTAMP_BEFORE_OR_AT Association only; metrics have different meanings; uncorrected V may favor many categories DEVELOPMENT_EDA_SAMPLE
~~~

Eta-squared sayısal değişkende sınıf grupları arasındaki varyans payıdır. Cramér’s V kategorik/ikili ilişki ölçüsüdür ve düzeltilmemiştir. Yüksek kardinalite ve seyrek hücreler V’yi etkileyebilir. Bu iki metriğin büyüklüklerini doğrudan yarıştırmayın. İlişkiler nedensellik veya model önemi değildir. Her satırda tamamlanmış gözlem sayısı ve en küçük sınıf sayısı raporlandı.

## 11. Geographical Distribution

Eyalet-sınıf ve eyalet-kaynak dağılımları geliştirme evreni üzerinden toplandı. Konum hexbin görünümü geliştirme örnekleminden gelir. Kayıt kapsamı, nüfus ve trafik hacmi paydaları bulunmadığından kayıt sayıları gerçek kaza riski olarak yorumlanamaz.

## 12. Source Distribution Shift

Kaynak-ay-sınıf dağılımı tam geliştirme dönemi için üretildi. Kaynak içi Severity yüzdeleri ayrıca örneklemde hesaplandı. Sağlayıcılar arasındaki farklılık nedensel açıklama oluşturmaz. TASK-02’de 2023 için Severity 1 ve 3 kaydı bulunmadığı görülmüştü. Bu mevcut uyarı dışında test döneminde yeni ayrıntılı ilişki analizi yapılmadı.

Geliştirme evreninde kaynak içi sınıf payları (%)

~~~text
 Source        1         2         3        4
Source1 1.104935 87.029097  6.327660 5.538308
Source2 0.040765 66.072557 33.469012 0.417666
Source3 0.033491 66.327619 33.504924 0.133965
~~~

Yıl içindeki sağlayıcı payları (%)

~~~text
year   Source1   Source2  Source3
2016 31.536849 68.074904 0.388247
2017 23.771573 75.133444 1.094984
2018 18.777269 79.958833 1.263899
2019 27.493259 70.481598 2.025143
2020 60.112069 38.026979 1.860952
2021 71.217641 27.592721 1.189638
~~~

## 13. Key Findings

Önerilen aday 2020-05-01. Beklenen train/validation Severity 1 sayıları 665.99 / 307.69. Aylık kapsam, kaynak değişimi ve hava erişilebilirliği birlikte gözden geçirilmelidir.

## 14. Presentation Materials

- reports/figures/eda/severity_class_distribution.png
- reports/figures/eda/sample_class_comparison.png
- reports/figures/eda/monthly_temporal_grid.png
- reports/figures/eda/calendar_distribution_grid.png
- reports/figures/eda/numerical_histograms_full.png
- reports/figures/eda/numerical_histograms_central.png
- reports/figures/eda/numerical_boxplots.png
- reports/figures/eda/numerical_skewness.png
- reports/figures/eda/top_categorical_values.png
- reports/figures/eda/boolean_distribution_grid.png
- reports/figures/eda/weather_availability_grid.png
- reports/figures/eda/weather_conditional_distributions.png
- reports/figures/eda/pearson_correlation.png
- reports/figures/eda/spearman_correlation.png
- reports/figures/eda/eda_boolean_correlation.png
- reports/figures/eda/eda_weather_safe_pearson.png
- reports/figures/eda/numerical_by_severity.png
- reports/figures/eda/feature_target_association_grid.png
- reports/figures/eda/road_infrastructure_by_severity.png
- reports/figures/eda/state_distribution_grid.png
- reports/figures/eda/location_density.png
- reports/figures/eda/source_distribution_grid.png

Dataset Examples ve describe için önceki görevlerin gerçek örnekleri ve terminal çıktıları referans alınır.

## 15. Computational Resource Usage

~~~json
{
  "execution_seconds": 88.867,
  "peak_process_ram_bytes": 775450624,
  "peak_process_ram_mib": 739.53,
  "measurement": "Windows OS peak working set and 100 ms process RSS sampling",
  "scope": "Successful main EDA execution; excludes failed initial attempt and separate visual revision"
}
~~~

## 16. Limitations and Risks

Ham dosya bütünlüğü boyut ve mtime ile denetlendi. SHA-256 tekrar hesaplanmadı. Önceki reports artefact’larının hashleri karşılaştırıldı. Başarılı ana script 88,87 saniyede çalıştı. İlk geçişin grafik modülü yükleme hatası nedeniyle tekrarı ve görsel alt etiket düzeltmesi için aynı örneklemin yeniden kurulmasıyla toplam üç CSV geçişi gerçekleşti. Kaynak kullanım ölçümü başarılı ana çalışmaya aittir, ayrı görsel revizyon için NOT_MEASURED. Çalışma gözlemseldir. Nadir sınıf ve seyrek kategori ilişkileri kararsız olabilir. EDA örnekleminin kapsamı her grafikte yer alır. Nihai veri seti, encoder/scaler/imputer ve modeller bu görevin çıktısı değildir.

## 17. Final Task Status

COMPLETE_WITH_WARNINGS
