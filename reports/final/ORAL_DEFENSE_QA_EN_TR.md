# Oral Defense Q&A Bank (45 Bilingual EN / TR Questions)

### Q01. What does the target variable Severity (1-4) actually measure?
**TR Soru:** Severity sınıfları (1-4) tam olarak neyi ölçer?
- **EN Answer:** It measures traffic-flow impact of an already-occurred accident (1 = lowest traffic delay, 4 = highest traffic delay), NOT medical injury or fatality severity.
- **TR Cevap:** Gerçekleşmiş bir kazanın trafik akışı üzerindeki etkisini ölçer (1 = en düşük trafik etkisi, 4 = en yüksek etki); tıbbi yaralanma veya ölüm sınıfı değildir.

### Q02. Why did you sample 250,000 rows from the 7,728,394-row raw dataset?
**TR Soru:** 7,728,394 satırlık ham veriden neden 250,000 satır örneklediniz?
- **EN Answer:** To ensure CPU-feasible deterministic execution of MICE, CTGAN, 30-trial Optuna LightGBM, and TabNet while exceeding the 20,000-row minimum by 12.5x via equal-probability PCG64 sampling without replacement within each temporal split.
- **TR Cevap:** 20,000 alt sınırını 12.5 kat aşarken MICE, CTGAN, 30 denemeli Optuna LightGBM ve TabNet'i CPU üzerinde deterministik ve tekrarlanabilir biçimde çalıştırabilmek için her zaman diliminde yerine koymadan eşit olasılıklı örnekleme yaptık.

### Q03. Why did you choose a chronological temporal split instead of a random train/test split?
**TR Soru:** Neden rastgele bölme yerine zamansal (chronological) bölme seçtiniz?
- **EN Answer:** Accidents occur over time (2016–2023). Random splitting leaks future traffic/source patterns into training and hides real temporal distribution shift (TRAIN->TEST label TVD=0.2537).
- **TR Cevap:** Kazalar zamana bağlıdır (2016–2023). Rastgele bölme gelecekteki trafik/kaynak desenlerini eğitime sızdırır ve gerçek zamansal kaymayı (TVD=0.2537) gizler.

### Q04. Why did you NOT delete statistical IQR outliers?
**TR Soru:** İstatistiksel IQR aykırı değerlerini neden silmediniz?
- **EN Answer:** Extreme weather or traffic-impact readings (e.g., storms, low visibility) can be valid real-world events; deleting them biases minority Severity 4 cases. Only the unverified 703.1 mph Wind_Speed record (raw_row_index=2638812) was excluded from synthetic donor pools while preserved in real TRAIN.
- **TR Cevap:** Aşırı hava veya görünürlük değerleri gerçek fırtına/kaza olayları olabilir; bunları silmek azınlık Severity 4 kayıtlarını bozar. Yalnızca doğrulanmamış 703.1 mph rüzgar kaydı gerçek TRAIN'de korunup sentetik donör havuzundan çıkarıldı.

### Q05. How did you handle zero-IQR features like Visibility(mi) and Precipitation(in)?
**TR Soru:** Visibility ve Precipitation gibi IQR=0 olan özelliklerle nasıl başa çıktınız?
- **EN Answer:** When IQR = Q3 - Q1 = 0, standard 1.5*IQR fences flag every non-median value, and RobustScaler would divide by zero. Our UnifiedPreprocessor applies an explicit zero-IQR fallback to StandardScaler for those columns.
- **TR Cevap:** IQR=0 olduğunda 1.5*IQR kuralı medyan dışı her değeri işaretler ve RobustScaler sıfıra böler. UnifiedPreprocessor bu sütunlarda otomatik olarak StandardScaler'a geri düşer (ROBUST_FALLBACK).

### Q06. What is the timestamp-guarded weather policy and why is it necessary?
**TR Soru:** Timestamp-guarded hava politikası nedir ve neden gereklidir?
- **EN Answer:** If Weather_Timestamp > Start_Time or is unknown, all 9 weather features are masked before any fit to prevent post-incident future leakage. Even Weather_Timestamp <= Start_Time does not prove real-time publication availability.
- **TR Cevap:** Weather_Timestamp kaza anından sonraysa veya bilinmiyorsa gelecek sızıntısını önlemek için 9 hava özelliği maskelenir. Kaza öncesi zaman damgası bile gerçek zamanlı yayın erişimini garanti etmez.

### Q07. Why were 17 raw columns excluded from the 46-column dataset?
**TR Soru:** 46 sütunluk ham veriden neden 17 sütun çıkarıldı?
- **EN Answer:** IDs, End_Time/End_Lat/End_Lng/Distance(mi) (post-incident leakage), free-text Description/Street/Zipcode/Airport_Code, constant Country, and Source (diagnostic metadata only) were excluded to leave 29 leak-free base features.
- **TR Cevap:** Kimlikler, kaza sonrası sızıntı içeren End_Time/End_Lat/End_Lng/Distance(mi), serbest metinler, sabit Country ve yalnız tanısal olan Source çıkarılarak 29 sızıntısız temel özellik bırakıldı.

### Q08. Are potential duplicates confirmed duplicates?
**TR Soru:** Potansiyel tekrar eden kayıtlar kesin kopya mıdır?
- **EN Answer:** No. Without an external incident ID or police report key, records sharing time/location are flagged as potential repeated incidents rather than deleted as confirmed duplicates.
- **TR Cevap:** Hayır. Dış bir polis/olay kimliği olmadığından aynı zaman/konumdaki kayıtlar kesin kopya olarak silinmeyip potansiyel tekrar olarak raporlandı.

### Q09. How did you prevent data leakage across temporal cross-validation folds?
**TR Soru:** Zamansal çapraz doğrulama fold'larında veri sızıntısını nasıl önlediniz?
- **EN Answer:** Each expanding fold (60k/90k/120k fit -> 30k eval) has its own independently fitted UnifiedPreprocessor, imputer, encoder, scaler, class weights, and fold-local synthetic generator. Full-TRAIN artifacts are never used inside folds.
- **TR Cevap:** Her genişleyen fold (60k/90k/120k -> 30k) kendi bağımsız imputer, encoder, scaler, sınıf ağırlığı ve fold-içi sentetik üreticisine sahiptir; Full-TRAIN artefaktları fold'lara taşınmaz.

### Q10. Why is the 5% missingness requirement marked CONDITIONAL instead of unconditional PASS?
**TR Soru:** %5 eksik veri kriteri neden koşulsuz PASS yerine CONDITIONAL olarak işaretlendi?
- **EN Answer:** Natural + 124,546 injected missing cells = 362,500, which is exactly 5.00% of the 29-feature base schema (7,250,000 cells) but 4.1429% of the 35-feature post-engineering schema (8,750,000 cells). Timestamp masking is excluded from the academic bound.
- **TR Cevap:** Doğal + 124,546 enjekte eksik hücre = 362,500; bu 29 temel özellikte tam %5.00 iken, 6 sıfır-eksikli döngüsel özellik eklendiğinde (35 özellik) %4.14'e düşer. Timestamp maskeleme akademik %5 hesabına katılmamıştır.

### Q11. Why did IterativeImputer (A1) outperform Median/Mode (B0) in reconstruction but not always in classification?
**TR Soru:** IterativeImputer (A1) yeniden yapılandırmada B0'ı geçtiği halde sınıflandırmada neden her zaman üstün olmadı?
- **EN Answer:** Lower numerical NMAE/NRMSE improves marginal weather recovery, but weather features carry weak incremental signal for traffic-impact Severity compared to geography and road attributes.
- **TR Cevap:** Daha düşük NMAE/NRMSE hava değişkenlerini daha iyi tahmin eder ancak hava özellikleri trafik etkisi sınıflandırmasında coğrafya ve yol özelliklerine göre çok sınırlı ek sinyal taşır.

### Q12. Why did you encode Hour, DayOfWeek, and Month as Sin/Cos pairs?
**TR Soru:** Hour, DayOfWeek ve Month değişkenlerini neden Sin/Cos çiftleri olarak kodladınız?
- **EN Answer:** Cyclical encoding preserves wrap-around continuity (e.g., 23:00 is adjacent to 00:00 and December to January) without imposing artificial linear jumps.
- **TR Cevap:** Döngüsel kodlama 23:00–00:00 ve Aralık–Ocak gibi sınırların sürekliliğini yapay sıçrama olmadan korur.

### Q13. Why did Perceptron and LightGBM receive 182 CSR columns while TabNet received 35 dense columns?
**TR Soru:** Perceptron ve LightGBM 182 CSR sütunu alırken TabNet neden 35 yoğun sütun aldı?
- **EN Answer:** Perceptron and LightGBM use One-Hot Encoding for nominal features (155 OHE + 12 Bool + 9 Num + 6 Cyclical = 182 CSR); TabNet natively learns categorical embeddings from integer category IDs (0 = unknown), keeping 35 dense features.
- **TR Cevap:** Perceptron ve LightGBM nominal sütunlar için One-Hot Encoding (182 CSR) kullanır; TabNet ise tamsayı kategori ID'lerinden (0=bilinmeyen) kendi gömme (embedding) katmanlarını öğrendiği için 35 yoğun özellik alır.

### Q14. Why did SMOTENC achieve much higher statistical fidelity than CTGAN?
**TR Soru:** SMOTENC neden istatistiksel sadakatte (fidelity) CTGAN'dan çok daha iyi çıktı?
- **EN Answer:** SMOTENC interpolates directly between k=5 nearest real neighbors (KS=0.0289, CorrDelta=0.0268), whereas CTGAN learns a deep generative distribution under a 30,000-row CPU cap and 50 epochs (KS=0.5142, CorrDelta=0.0932).
- **TR Cevap:** SMOTENC doğrudan k=5 en yakın gerçek komşu arasında interpolasyon yapar (KS=0.0289), CTGAN ise 30,000 satırlık CPU sınırı ve 50 epoch altında derin dağılım öğrenmeye çalışır (KS=0.5142).

### Q15. What happened in TASK-14 CTGAN and how did TASK-14A resolve it without cheating?
**TR Soru:** TASK-14 CTGAN'da ne oldu ve TASK-14A bunu hile yapmadan nasıl çözdü?
- **EN Answer:** Under the initial 50x candidate budget, CTGAN had a 909-row Severity 1 shortfall (TASK-14 PARTIAL). TASK-14A loaded the exact frozen checkpoints with seed=43 (zero retraining, zero label overwrite, zero SMOTENC fallback) and completed all 909 valid Severity 1 rows via bounded rejection sampling.
- **TR Cevap:** İlk 50x aday bütçesinde CTGAN 909 Severity 1 eksiğiyle PARTIAL kaldı. TASK-14A dondurulmuş checkpoint'leri yeniden eğitmeden, etiket değiştirmeden ve SMOTENC'e düşmeden seed=43 sınırlı red örneklemesiyle 909 geçerli kaydı tamamladı.

### Q16. What is the difference between TSTR_WITH_FROZEN_REAL_PREPROCESSING and synthetic-only preprocessing?
**TR Soru:** TSTR_WITH_FROZEN_REAL_PREPROCESSING ile yalnız-sentetik ön-işleme arasındaki fark nedir?
- **EN Answer:** In primary TSTR, the classifier trains only on synthetic rows, but the shared imputer/encoder was fitted on real TRAIN; our separate sensitivity experiment fits preprocessing strictly on the synthetic utility pool for full transparency.
- **TR Cevap:** Birincil TSTR'de sınıflandırıcı yalnız sentetik veride eğitilir ama ortak imputer/encoder gerçek TRAIN'de öğrenilmiştir; ek duyarlılık deneyinde ön-işleme de yalnızca sentetik havuzda öğrenilerek ayrı raporlandı.

### Q17. Does generating synthetic data automatically improve classification?
**TR Soru:** Sentetik veri üretmek sınıflandırma performansını otomatik olarak artırır mı?
- **EN Answer:** No. On locked TEST, TabNet+SMOTENC gained +0.0216 Macro F1 over Real TabNet, while LightGBM+ROS (+0.0098) beat synthetic CTGAN and matched/exceeded SMOTENC. Effects are model- and shift-dependent.
- **TR Cevap:** Hayır. Kilitli TEST'te TabNet+SMOTENC gerçek TabNet'e göre +0.0216 kazandırdı ama LightGBM'de basit ROS (+0.0098) sentetik yöntemleri geçti; etki modele ve dağılım kaymasına bağlıdır.

### Q18. Why did you include Random Oversampling (ROS) as a control alongside SMOTENC and CTGAN?
**TR Soru:** SMOTENC ve CTGAN yanında neden Random Oversampling (ROS) kontrolü eklediniz?
- **EN Answer:** To test whether gains come from genuine synthetic interpolation/generation or simply from changing class frequencies. ROS matched exact class budgets and actually became the best observed LightGBM candidate on TEST (0.2789).
- **TR Cevap:** Kazancın gerçek sentetik üretimden mi yoksa sadece sınıf frekansını artırmaktan mı geldiğini ayırt etmek için. ROS birebir aynı bütçeyle TEST'te en yüksek gözlenen LightGBM skorunu (0.2789) üretti.

### Q19. Why did you exclude raw_row_index=2638812 from synthetic donors but keep it in real TRAIN?
**TR Soru:** raw_row_index=2638812 kaydını neden sentetik donörlerden çıkarıp gerçek TRAIN'de tuttunuz?
- **EN Answer:** Its 703.1 mph Wind_Speed would distort synthetic k-NN interpolations and GAN numeric ranges if used as a donor, while keeping it in real TRAIN preserves frozen preprocessing integrity.
- **TR Cevap:** 703.1 mph rüzgar değeri donör olarak kullanılırsa sentetik interpolasyon ve GAN aralıklarını bozar; gerçek TRAIN'de korunması ise dondurulmuş ön-işleme bütünlüğünü korur.

### Q20. How did you verify that synthetic records are physically valid?
**TR Soru:** Sentetik kayıtların fiziksel olarak geçerli olduğunu nasıl doğruladınız?
- **EN Answer:** Hard domain checks enforced Lat in [-90,90], Lng in [-180,180], Humidity in [0,100], Pressure > 0, non-negative Visibility/Wind_Speed/Precipitation, valid TRAIN categories, and exact unit-circle cyclical consistency.
- **TR Cevap:** Enlem/boylam, nem [0,100], pozitif basınç, negatif olmayan görünürlük/rüzgar/yağış, geçerli TRAIN kategorileri ve birim çember tutarlılığı otomatik kontrollerle doğrulandı.

### Q21. How was Perceptron trained across epochs without leaking validation data?
**TR Soru:** Perceptron epoch'lar boyunca validation sızıntısı olmadan nasıl eğitildi?
- **EN Answer:** Via incremental partial_fit over deterministic per-epoch shuffles up to 30 epochs (checkpoints 1, 5, 10, 20, 30) across 3 temporal folds; ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epochs was selected strictly on mean CV Macro F1.
- **TR Cevap:** 3 zamansal fold üzerinde deterministik epoch karıştırmalarıyla partial_fit (1, 5, 10, 20, 30 kontrol noktaları) kullanıldı; ROBUST_FALLBACK / eta0=0.01 / l2 / 20 epoch yalnızca ortalama CV Macro F1 ile seçildi.

### Q22. Why did LightGBM Trial #15 have 400 boosting iterations but 1,600 trees?
**TR Soru:** LightGBM Trial #15'te neden 400 iterasyon ama 1,600 ağaç var?
- **EN Answer:** In 4-class multiclass GBDT, each boosting iteration fits 1 tree per class (400 x 4 = 1,600 trees).
- **TR Cevap:** 4 sınıflı çok-sınıflı GBDT'de her boosting iterasyonunda her sınıf için 1 ağaç eğitilir (400 x 4 = 1,600 ağaç).

### Q23. Why did you disable early stopping during Optuna LightGBM tuning?
**TR Soru:** Optuna LightGBM aramasında neden early stopping kullanmadınız?
- **EN Answer:** Using the same fold evaluation set for both early stopping and the Optuna trial objective introduces selection optimism; instead n_estimators was tuned directly as an Optuna hyperparameter.
- **TR Cevap:** Aynı fold değerlendirme setini hem early stopping hem Optuna hedefi için kullanmak iyimserlik yanlılığı yaratır; bunun yerine n_estimators doğrudan Optuna parametresi olarak arandı.

### Q24. How did you verify TabNet's weights parameter and prevent double weighting?
**TR Soru:** TabNet'in weights parametresini nasıl doğruladınız ve çift ağırlıklandırmayı nasıl önlediniz?
- **EN Answer:** We verified pytorch-tabnet's source code (weights!=0 triggers weighted random sampling), so we fixed weights=0 and passed normalized class weights explicitly to PyTorch CrossEntropyLoss aligned with [1->0, 2->1, 3->2, 4->3].
- **TR Cevap:** Kaynak kodda weights!=0'ın ağırlıklı örnekleme yaptığını doğruladık; bu yüzden weights=0 sabitleyip normalize ağırlıkları doğrudan PyTorch CrossEntropyLoss'a [1->0, 2->1, 3->2, 4->3] sırasıyla verdik.

### Q25. Why did all CV-selected models fall back to P_IDENTITY in TASK-20 decision policy search?
**TR Soru:** TASK-20 karar politikası aramasında neden tüm CV kazananları P_IDENTITY'ye geri döndü?
- **EN Answer:** Out of 540 OOF policy evaluations, 15 non-identity policies passed all false-positive protection rules (FPR <= 0.01 per fold, precision >= 2x prevalence, no fold loss > 0.02), and none improved the overall CV winners cleanly.
- **TR Cevap:** 540 OOF politikasından yalnızca 15'i yanlış pozitif koruma kurallarını (fold başına FPR <= 0.01, precision >= 2x prevalans) geçti ve genel CV kazananlarında kabul edilebilir net kazanç üretmedi.

### Q26. Why did Majority Dummy achieve 91.7% Accuracy on TEST while LightGBM got 65.2%?
**TR Soru:** Majority Dummy TEST'te %91.7 doğruluk alırken LightGBM neden %65.2 aldı?
- **EN Answer:** Because Severity 2 rose to 91.69% of TEST records! Predicting Severity 2 for every accident gives 91.69% accuracy with 0% recall on Severity 1, 3, and 4 (Balanced Accuracy = 0.2500). That is why Macro F1 is our primary metric.
- **TR Cevap:** Çünkü TEST kayıtlarının %91.69'u Severity 2! Her kazaya Severity 2 demek %91.69 doğruluk ama azınlık sınıflarda %0 recall (Balanced Accuracy=0.2500) verir. Bu nedenle birincil metriğimiz Macro F1'dir.

### Q27. Why is Dummy's macro trapezoidal PR-AUC equal to 0.625 when its Average Precision is 0.250?
**TR Soru:** Dummy'nin Average Precision değeri 0.250 iken macro trapezoidal PR-AUC neden 0.625 çıktı?
- **EN Answer:** Verified in our unit fixture (Erratum #4): for constant scores, sklearn's precision_recall_curve connects (recall=0, precision=1) linearly to (recall=1, precision=prevalence), giving trapezoid area (1+prevalence)/2 and macro mean 0.625 — a geometric artifact, not skill.
- **TR Cevap:** Unit fixture (Erratum #4) ile doğrulandı: sabit skorlarda precision_recall_curve (0,1) ile (1,prevalence) arasında doğrusal çizgi çizer ve (1+prevalence)/2 yamuk alanı (makro 0.625) üretir; bu sıralama becerisi değil geometrik artefakttır.

### Q28. Which model won on final locked TEST?
**TR Soru:** Kilitli nihai TEST setinde hangi model kazandı?
- **EN Answer:** Among the 3 pre-registered Primary CV-selected families, LightGBM won (Macro F1 = 0.2688, ROC-AUC = 0.6189) over TabNet (0.2565) and Perceptron (0.1764). Across all 10 registered candidates, Secondary LightGBM ROS achieved the highest observed Macro F1 (0.2789).
- **TR Cevap:** Önceden seçilmiş 3 birincil aile içinde LightGBM (Macro F1 = 0.2688, ROC-AUC = 0.6189), TabNet'i (0.2565) ve Perceptron'u (0.1764) geçti. 10 kayıtlı aday arasında en yüksek gözlenen skor Secondary LightGBM ROS'tur (0.2789).

### Q29. Why did you run BOTH row-stratified and calendar-week block bootstraps on TEST?
**TR Soru:** TEST üzerinde neden hem satır-bazlı hem takvim-haftası blok bootstrap çalıştırdınız?
- **EN Answer:** Row-level bootstrap assumes independent rows, which ignores temporal autocorrelation in accident feeds. Calendar-week block bootstrap (1,000 replicates) accounts for weekly temporal dependence and confirmed LightGBM > TabNet > Perceptron strictly above zero.
- **TR Cevap:** Satır-bazlı bootstrap bağımsızlık varsayar ve zamansal otokorelasyonu yok sayar. Takvim-haftası blok bootstrap (1,000 tekrar) haftalık bağımlılığı korur ve LightGBM > TabNet > Perceptron üstünlüğünü sıfırın üzerinde doğruladı.

### Q30. How did you guarantee TASK-21 did not tune on TEST?
**TR Soru:** TASK-21'de TEST üzerinde ayar yapılmadığını nasıl garanti ettiniz?
- **EN Answer:** All 10 candidates were locked in final_test_candidate_registry.json with SHA-256 checksums before TEST opened, all 10 prediction Parquets were written and SHA-256 locked BEFORE reading TEST Severity labels, and no model or policy was changed afterward.
- **TR Cevap:** Tüm 10 aday TEST açılmadan önce SHA-256 ile kilitlendi, 10 tahmin Parquet dosyası gerçek TEST Severity etiketleri okunmadan önce diske yazılıp kilitlendi ve sonrasında hiçbir ayar değiştirilmedi.

### Q31. Why did Severity 1 performance collapse so severely on TEST?
**TR Soru:** Severity 1 performansı TEST üzerinde neden bu kadar sert çöktü?
- **EN Answer:** Severity 1 OvR ROC-AUC fell from 0.708 (VAL) to 0.433 (TEST) in LightGBM and 0.769 to 0.495 in TabNet — proving ranking degradation under severe temporal/source shift (Source1 jumped 27.5%->88.1%, and 2023-01..03 had zero Severity 1 records).
- **TR Cevap:** Severity 1 OvR ROC-AUC değeri LightGBM'de 0.708'den 0.433'e, TabNet'te 0.769'dan 0.495'e düştü. Bu durum yalnızca eşik değil, ağır zamansal/kaynak kayması (Source1 %27.5->%88.1, 2023'te 0 Severity 1) altında sıralama çöküşünü kanıtlar.

### Q32. Can you claim that Source feed changes CAUSED the Severity 1 collapse?
**TR Soru:** Kaynak (Source) değişiminin Severity 1 çöküşüne KESİN OLARAK neden olduğunu söyleyebilir misiniz?
- **EN Answer:** No. Source shift is an OBSERVED co-occurring shift and a PLAUSIBLE_EXPLANATION, but because external feed labeling policies were not independently audited, causal attribution remains NOT_ESTABLISHED.
- **TR Cevap:** Hayır. Source kayması gözlemlenmiş (OBSERVED) bir değişim ve makul bir açıklamadır (PLAUSIBLE_EXPLANATION), ancak dış etiketleme politikaları doğrulanamadığı için kesin nedensellik kanıtlanmamıştır (NOT_ESTABLISHED).

### Q33. Why did No-Weather LightGBM (0.2732) slightly edge 35-feature Weather LightGBM (0.2691) on TEST?
**TR Soru:** No-Weather LightGBM (0.2732) TEST'te 35 özellikli Weather LightGBM'i (0.2691) neden hafifçe geçti?
- **EN Answer:** Under heavy timestamp masking (~48% of weather cells masked) and weather covariate shift (Weather_Condition TVD=0.476), weather adds minimal incremental signal (Weather bundle permutation drop = +0.0027) and the +0.0040 TEST delta straddles zero on block bootstrap.
- **TR Cevap:** Yoğun zaman-damgası maskelemesi ve hava dağılım kayması (Weather_Condition TVD=0.476) altında hava paketi permütasyon etkisi çok küçüktür (+0.0027); +0.0040 fark blok bootstrap'ta sıfırı kesmektedir.

### Q34. Do state-level error rates show which US states have the most dangerous roads?
**TR Soru:** Eyalet bazlı hata oranları ABD'deki en tehlikeli yolları mı gösterir?
- **EN Answer:** Absolutely not. State error rates (e.g., CA 15.0%, FL 34.4%, VA 61.4%) reflect model misclassification under class/source shift, NOT road safety or crash risk.
- **TR Cevap:** Kesinlikle hayır. Eyalet hata oranları (CA %15.0, FL %34.4, VA %61.4) yol güvenliği veya kaza riskini değil, sınıf/kaynak kayması altındaki model hata yoğunluğunu gösterir.

### Q35. What does the 3-model agreement analysis reveal?
**TR Soru:** Üçlü model uyum (agreement) analizi neyi ortaya koyuyor?
- **EN Answer:** All 3 primary models are simultaneously wrong on 9,162 TEST records (18.32%), including 98.4% of Severity 1 (929/944) and 50.6% of Severity 4 (618/1,222) — showing shared structural difficulty rather than isolated single-model noise.
- **TR Cevap:** Üç birincil model 9,162 TEST kaydında (%18.32) aynı anda yanılıyor; buna Severity 1'in %98.4'ü ve Severity 4'ün %50.6'sı dahil. Bu durum tekil model gürültüsünden ziyade ortak yapısal zorluğu gösterir.

### Q36. How do LightGBM and TabNet differ in 'what the models look at'?
**TR Soru:** LightGBM ve TabNet 'neye baktıkları' açısından nasıl ayrışıyor?
- **EN Answer:** LightGBM distributes gain across many features (46.45% Geography across Start_Lng, Start_Lat, State, Timezone + temporal/road/weather), whereas TabNet's sparsemax masks zero out ~90–92% of features per step, selecting only 2.6–3.7 active features per incident.
- **TR Cevap:** LightGBM kazancını geniş bir özellik setine yayarken (%46.45 coğrafya + zaman/yol/hava), TabNet'in sparsemax maskeleri her adımda özelliklerin %90–92'sini sıfırlayarak olay başına yalnızca 2.6–3.7 aktif özellik seçer.

### Q37. How did you verify LightGBM TreeSHAP correctness?
**TR Soru:** LightGBM TreeSHAP doğruluğunu nasıl kanıtladınız?
- **EN Answer:** Using native LightGBM pred_contrib=True on VALIDATION (n=512), we verified exact raw-margin additivity base_value + sum(SHAP) = raw_score to within 2.04e-14 (Primary) and 3.20e-14 (Real-Only), and grouped OHE contributions signed-first before taking mean(|.|).
- **TR Cevap:** VALIDATION (n=512) üzerinde LightGBM pred_contrib=True ile base_value + sum(SHAP) = raw_score toplanabilirliğini 2.04e-14 / 3.20e-14 hassasiyetle doğruladık ve OHE sütunlarını önce işaretli toplayıp sonra mutlak ortalama aldık.

### Q38. Why did you compute SHAP and permutation importance on VALIDATION instead of TEST?
**TR Soru:** SHAP ve permutation importance neden TEST yerine VALIDATION üzerinde hesaplandı?
- **EN Answer:** To strictly uphold TEST_EVALUATION_COMPLETED / NO_FURTHER_TUNING_ON_TEST governance — zero new inference or perturbation was run on TEST after TASK-21.
- **TR Cevap:** TEST_EVALUATION_COMPLETED ve NO_FURTHER_TUNING_ON_TEST yönetişimini korumak için; TASK-21 sonrası TEST üzerinde sıfır yeni çıkarım veya permütasyon yapılmıştır.

### Q39. Does high feature importance or SHAP prove causal accident mechanisms?
**TR Soru:** Yüksek özellik önemi veya SHAP nedensel kaza mekanizmasını kanıtlar mı?
- **EN Answer:** No. Tree gain, linear coefficients, sparsemax attention, TreeSHAP, and permutation drops are predictive diagnostics subject to correlation and cardinality biases; none establish causality.
- **TR Cevap:** Hayır. Ağaç kazancı, katsayılar, sparsemax maskeleri, TreeSHAP ve permütasyon düşüşleri korelasyon ve kardinalite yanlılığına açık tahminsel tanılardır; nedensellik kanıtlamaz.

### Q40. Is this system ready for operational emergency dispatch or traffic deployment?
**TR Soru:** Bu sistem operasyonel acil sevk veya trafik yönetimi için kullanıma hazır mı?
- **EN Answer:** No — explicitly NOT_READY_FOR_OPERATIONAL_DEPLOYMENT due to low Macro F1 (0.2688–0.2789), Severity 1 collapse, uncalibrated probabilities (ECE 0.018–0.126), weather timestamp ambiguity, and strong temporal drift. Suitable for retrospective research only.
- **TR Cevap:** Hayır — düşük Macro F1 (0.2688–0.2789), Severity 1 çöküşü, kalibre edilmemiş olasılıklar, hava zaman damgası belirsizliği ve ağır zamansal kayma nedeniyle operasyonel dağıtıma hazır değildir; yalnız geriye dönük araştırma içindir.

### Q41. How does UnifiedPreprocessor guarantee zero leakage in Python?
**TR Soru:** UnifiedPreprocessor Python kodunda sıfır sızıntıyı nasıl garanti ediyor?
- **EN Answer:** In src/unified_preprocessing.py, fit() checks batch.role == 'TRAIN'/'FOLD_TRAIN' and exact index equality against authorized fit_ids, while transform() rejects unauthorized rows and never refits imputers, encoders, or scalers.
- **TR Cevap:** src/unified_preprocessing.py içinde fit() yalnızca yetkili TRAIN/FOLD_TRAIN rolünü ve tam fit_ids indeksini kabul eder; transform() yetkisiz satırları reddeder ve hiçbir dönüştürücüyü yeniden fit etmez.

### Q42. How did you handle sparse OHE matrices efficiently during grouped permutation?
**TR Soru:** Grouped permutation sırasında seyrek OHE matrislerini nasıl verimli işlediniz?
- **EN Answer:** In src/explainability_utils.py, we kept matrices sparse (no dense OHE conversion), permuted entire OHE/cyclical column blocks together using shared row permutations via scipy.sparse.hstack, and restored exact column order in O(nnz).
- **TR Cevap:** src/explainability_utils.py içinde matrisleri yoğunlaştırmadan (dense çevirmeden), tüm OHE/döngüsel blokları paylaşılan satır permütasyonlarıyla scipy.sparse.hstack üzerinden birlikte karıştırıp O(nnz) sürede sütun sırasını koruduk.

### Q43. Why did you include an explicit Errata section instead of silently editing old reports?
**TR Soru:** Eski raporları sessizce düzeltmek yerine neden açık bir Errata bölümü eklediniz?
- **EN Answer:** Scientific auditability requires preserving immutable historical logs and reconciling discrepancies transparently (e.g., TASK-22 Peak RAM key mismatch -> NOT_MEASURED, TASK-21 Dummy PR-AUC=0.625 endpoint artifact).
- **TR Cevap:** Bilimsel denetlenebilirlik geçmiş kayıtların değiştirilmemesini ve tutarsızlıkların (ör. TASK-22 Peak RAM anahtar uyuşmazlığı, Dummy PR-AUC=0.625 artefaktı) şeffaf biçimde belgelenmesini gerektirir.

### Q44. Why did LightGBM Gain and TabNet Global Importance have moderate Spearman correlation (0.27) while their Permutation ranks agreed more strongly (0.58)?
**TR Soru:** LightGBM Gain ile TabNet Global Importance Spearman korelasyonu düşükken (0.27) Permutation sıralamaları neden daha uyumlu (0.58)?
- **EN Answer:** Native metrics measure different internal quantities (split gain vs sparsemax attention), whereas grouped Macro F1 permutation evaluates both models on the exact same external VALIDATION performance drop.
- **TR Cevap:** Yerel metrikler farklı iç nicelikleri (bölünme kazancı vs sparsemax dikkati) ölçerken, ortak grouped Macro F1 permutation her iki modeli aynı dış VALIDATION performans düşüşü üzerinden değerlendirir.

### Q45. What are the highest-priority future research directions?
**TR Soru:** En öncelikli gelecek araştırma yönleri nelerdir?
- **EN Answer:** Source-aware domain adaptation or temporal re-weighting, post-hoc probability calibration on a dedicated chronological calibration split, richer roadway/traffic-volume features (speed limit, lane count), and periodic temporal retraining protocols.
- **TR Cevap:** Kaynak-duyarlı alan uyarlaması veya zamansal yeniden ağırlıklandırma, ayrı bir kronolojik kalibrasyon setinde olasılık kalibrasyonu, yol/trafik hacmi öznitelikleri ve periyodik zamansal yeniden eğitim protokolleri.
