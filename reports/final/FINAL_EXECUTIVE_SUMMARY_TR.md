# ABD Trafik Kazası Şiddet Tahmini: Eksik Veri Doldurma, Sentetik Veri Üretimi, Makine Öğrenmesi ve Zamansal Genelleme Üzerine Karşılaştırmalı Bir Çalışma

**Belge Türü:** Nihai Akademik Proje Raporu (Türkçe Tam Özet Rapor)  
**Veri Seti Sürümü:** `WORKING_DATASET_V1` (KİLİTLİ)  
**Değerlendirme Yönetişimi:** `TEST_EVALUATION_COMPLETED` · `NO_FURTHER_TUNING_ON_TEST`  
**Öğrenci / Ekip / Danışman Bilgileri:** `[Öğrenci 1 / 2 / 3 Ad-Soyad ve Numara Yer Tutucu]` · `[Öğretim Üyesi / Kurum Yer Tutucu]`

---

## Özet

Bu çalışma, **US Accidents (Mart 2023)** veri seti (`7.728.394` ham kayıt × `46` sütun) üzerinden deterministik kronolojik örnekleme ile oluşturulan `250.000` kayıtlık (`150.000` TRAIN `2016–2020`, `50.000` VALIDATION `2020–2021`, `50.000` kilitli TEST `2022–2023`) dengesiz çok-sınıflı tablo verisinde **trafik akışı etkisi şiddetini** (`Severity` 1–4) tahmin etmek için uçtan uca, sızıntısız bir makine öğrenmesi karşılaştırması sunmaktadır. `Severity` bu veri setinde tıbbi yaralanma veya ölüm değil, gerçekleşmiş bir kazanın **trafik akışı üzerindeki gecikme etkisini** ifade eder.

Çalışmada zaman-damgası korumalı hava verisi maskelemesi (`Weather_Timestamp <= Start_Time`), temel (`B0` Medyan/Mod) ve ileri (`A1` `IterativeImputer` BayesianRidge) eksik veri doldurma, iki farklı sentetik veri üretim yöntemi (`SMOTENC` ve `CTGAN` + TASK-14A checkpoint kurtarma), sınıf dengesizliği politikaları (`540` OOF değerlendirme) ve üç model ailesi (**Perceptron**, Optuna ile ayarlanmış **LightGBM** ve derin seyrek-dikkatli **TabNet**) sistematik olarak karşılaştırılmıştır.

Kilitli 2022–2023 TEST setinde (`n=50.000`), önceden CV ile seçilen üç birincil aday arasında **LightGBM (ROS+w0.25)** en yüksek Macro F1 (`0.268774`, Balanced Accuracy `0.3712`, Macro OvR ROC-AUC `0.6189`) skoruna ulaşarak **TabNet (ROS+w0.25)** (`0.256532`, ROC-AUC `0.5871`) ve **Perceptron (ROS)** (`0.176448`, ROC-AUC `0.5035`) modellerini hem satır-bazlı hem takvim-haftası blok bootstrap (%95 güven aralıkları sıfırın kesinlikle üzerinde) testlerinde geçmiştir. Tüm 10 kayıtlı aday arasında en yüksek gözlenen skor ağırlıksız **LightGBM + ROS** (`0.278932`), en yüksek yalnızca-gerçek (real-only) skor ise **No-Weather LightGBM** (`0.273161`) olmuştur.

---

## 1. Veri Seti, Kalite Denetimi ve Zamansal Bölme (Bölüm 1–4)

- **Ham vs. Çalışma Verisi:** `7.728.394` ham kayıttan (`2.85 GiB`) her zaman diliminde yerine koymadan eşit olasılıklı (`PCG64`, seed `42`) örnekleme ile `250.000` satır kilitlendi; kimlik, kaza sonrası sızıntı (`End_Time`, `End_Lat`, `End_Lng`, `Distance(mi)`) ve serbest metin içeren 17 sütun çıkarılarak `29` temel + `6` döngüsel zaman = `35` birincil öznitelik oluşturuldu.
- **Aykırı Değer (IQR) Politikası:** Aşırı hava koşulları gerçek trafik olayları olduğundan IQR işaretli kayıtlar silinmedi; `Visibility` ve `Precipitation` için `IQR = 0` durumu `ROBUST_FALLBACK` (StandardScaler geçişi) ile çözüldü. Doğrulanmamış `703.1 mph` rüzgar kaydı (`raw_row_index=2638812`) gerçek TRAIN'de korunup yalnızca sentetik donör havuzundan çıkarıldı.
- **Zamansal Bölme ve Sızıntı Önleme:** Rastgele bölme gelecek sızıntısına yol açacağından kronolojik bölme ve 3 genişleyen zamansal CV fold'u (`60k/90k/120k -> 30k`) kullanıldı. Kaza sonrası kaydedilen veya zaman damgası bilinmeyen 9 hava özniteliği maskelendi (`TRAIN=566.379`, `VAL=217.679`, `TEST=217.499` hücre).

## 2. Eksik Veri, Ön-İşleme ve Sentetik Üretim (Bölüm 5–8)

- **%5 Eksik Veri Kriteri (`CONDITIONAL`):** Doğal eksiklik + `124.546` enjekte hücre = `362.500` hücre; 29 temel özellik şemasında tam **`%5.0000`** (`362.500 / 7.250.000`), 35 mühendislik sonrası şemada **`%4.1429`** (`362.500 / 8.750.000`) olduğundan koşulsuz PASS yerine `CONDITIONAL` olarak raporlandı.
- **MVI Bulgusu (`B0` vs `A1`):** `A1` (MICE BayesianRidge) sayısal yeniden yapılandırmada (NMAE/NRMSE) daha iyi olsa da sınıflandırmada `B0`'a karşı tutarlı üstünlük sağlamadı.
- **SMOTENC vs. CTGAN:** Full-TRAIN için eşleştirilmiş `11.756` sentetik kayıt (`2.524` Sev1 + `9.232` Sev4 -> `161.756`) üretildi. TASK-14 CTGAN'ın `909` Severity 1 eksiği TASK-14A'da yeniden eğitim yapılmadan dondurulmuş checkpoint örneklemesiyle tamamlandı. İstatistiksel sadakatte **SMOTENC** açık ara üstün çıktı (KS `0.0289` vs `0.5142`, CorrDelta `0.0268` vs `0.0932`). Ancak sentetik veri tüm modellerde otomatik kazanç üretmedi: TEST'te TabNet+SMOTENC gerçek TabNet'e göre `+0.0216` kazandırırken, LightGBM'de basit ROS (`0.2789`) sentetik yöntemleri geçti.

## 3. Model Mühendisliği ve Kilitli TEST Sonuçları (Bölüm 9–11)

| candidate_id | model_family | selection_basis | val_macro_f1 | test_macro_f1 | test_balanced_accuracy | test_macro_roc_auc | test_sev1_recall | test_sev4_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PRIM_PERC_P17-06_ROS | Perceptron | PRIMARY_CV_SELECTED | 0.241933 | 0.176448 | 0.270171 | 0.503513 | 0.005297 | 0.055023 |
| PRIM_LGBM_I20-L02_LGBM_ROS_W025 | LightGBM | PRIMARY_CV_SELECTED | 0.310656 | 0.268774 | 0.371173 | 0.618854 | 0.003178 | 0.141302 |
| PRIM_TABN_I20-T02_TABNET_ROS_W025 | TabNet | PRIMARY_CV_SELECTED | 0.286371 | 0.256532 | 0.320907 | 0.587091 | 0.008475 | 0.112368 |
| REF_DUMMY_MAJORITY | Dummy | CONTROLLED_REFERENCE | 0.231388 | 0.239157 | 0.25 | 0.5 | 0.0 | 0.0 |
| REF_P17_01_REAL_B0 | Perceptron | CONTROLLED_REFERENCE | 0.263042 | 0.209569 | 0.27562 | 0.527756 | 0.012712 | 0.051623 |
| REF_L18_01_REAL_B0 | LightGBM | CONTROLLED_REFERENCE | 0.313957 | 0.269112 | 0.331164 | 0.618332 | 0.0 | 0.10212 |
| REF_T19_01_REAL_B0 | TabNet | CONTROLLED_REFERENCE | 0.266388 | 0.250481 | 0.269882 | 0.558959 | 0.0 | 0.003205 |
| REF_L18_10_NO_WEATHER | LightGBM | CONTROLLED_REFERENCE | 0.313967 | 0.273161 | 0.348417 | 0.639995 | 0.0 | 0.130056 |
| SEC_DEV_L18_08_ROS | LightGBM | SECONDARY_DEVELOPMENT_REFERENCE | 0.315822 | 0.278932 | 0.356244 | 0.620798 | 0.001059 | 0.144504 |
| SEC_DEV_T19_04_SMOTENC | TabNet | SECONDARY_DEVELOPMENT_REFERENCE | 0.33222 | 0.272047 | 0.312259 | 0.572559 | 0.009534 | 0.106756 |

- **Majority Dummy Uyarısı:** TEST'te Severity 2 oranı `%91.69` olduğu için Dummy `%91.69` Accuracy alsa da Balanced Accuracy `0.2500`'dır; Dummy trapezoidal PR-AUC `0.6250` ise sabit skor uç-nokta geometrisinin ürettiği bir artefakttır (`AP = 0.2500`, Erratum #8).

## 4. Hata Analizi, Zamansal Kayma ve Açıklanabilirlik (Bölüm 12–13)

- **Zamansal ve Kaynak Kayması:** `TRAIN -> TEST` etiket TVD = `0.2537` (Severity 2 `%67.8 -> %91.7`, Severity 3 `%28.7 -> %4.0`), `Source1` payı `%27.46 -> %88.12`, ve `2023-01..03` aylarında Severity 1 ve 3 tamamen yok. Severity 1 OvR ROC-AUC VALIDATION'dan TEST'e geçerken LightGBM'de `0.708 -> 0.433`, TabNet'te `0.769 -> 0.495`'e çöktü. Üç birincil model `9.162` (%18.32) kayıtta ortak hata yapıyor.
- **Modeller Neye Bakıyor (VALIDATION Açıklanabilirliği):** LightGBM kazancının **`%46.45`**'i coğrafyadan (`Start_Lng %16.43`, `Start_Lat %15.25`, `State %13.39`, `Timezone %1.38`) geliyor ve Coğrafya paketi permütasyonu en büyük Macro F1 düşüşünü üretiyor (`LGBM +0.0610`, `TabNet +0.0276`, `Perceptron +0.0280`), oysa 9 hava özelliğinin tamamının permütasyon etkisi çok sınırlı (`LGBM +0.0027`, `TabNet -0.0049`). TabNet sparsemax maskeleri adım başına özelliklerin `%89.5–92.5`'ini sıfırlayarak yalnızca `2.6–3.7` aktif özellik seçiyor. TreeSHAP toplanabilirliği `<= 3.20e-14` ile doğrulandı.

## 5. İş Sonuçları, Kısıtlar ve Akademik Uyum (Bölüm 14–15)

- **Akademik Uyum:** `18` yönerge maddesinin `15` tanesi `PASS`, `1` tanesi `CONDITIONAL` (%5 eksik veri 29-vs-35 payda ayrımı), `2` tanesi `PENDING_ORAL_DEFENSE` durumundadır.
- **Operasyonel Dağıtım Kararı:** Düşük Macro F1, Severity 1 sıralama çöküşü, kalibre edilmemiş olasılıklar ve ağır zamansal kayma nedeniyle sistem **`NOT_READY_FOR_OPERATIONAL_DEPLOYMENT`** durumundadır; yalnızca geriye dönük trafik-etkisi analitiği ve akademik araştırma için uygundur.
