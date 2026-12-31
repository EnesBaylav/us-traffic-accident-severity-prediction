# TASK-18 Presentation Notes — LightGBM + Optuna (EN / TR)

## 1. How Does LightGBM Work? / LightGBM Nasıl Çalışır?
- **EN:** LightGBM (*Light Gradient Boosting Machine*) builds an ensemble of histogram-based decision trees sequentially using leaf-wise growth (`num_leaves`), where each iteration adds 4 trees (one per Severity class) to minimize multiclass log loss. It natively handles sparse CSR matrices and original-unit numerical features without scaling.
- **TR:** LightGBM, histogram tabanlı karar ağaçlarını yaprak-öncelikli (*leaf-wise*) büyüme ile sıralı olarak oluşturur; her boosting iterasyonunda 4 sınıf için 4 ağaç ekleyerek çok sınıflı log-kaybını minimize eder. Ölçekleme gerektirmeden seyrek CSR matrisleriyle doğrudan çalışır.

## 2. Why Did We Use Optuna? / Neden Optuna Kullandık?
- **EN:** Optuna uses Tree-structured Parzen Estimator (TPE) Bayesian optimization to explore conditional hyperparameter spaces (`num_leaves <= 2^max_depth`, zero-inclusive `reg_alpha/reg_lambda`) far more efficiently than grid search, while persisting all trials to SQLite for full auditability and resumability.
- **TR:** Optuna, TPE Bayesçi optimizasyonu ile koşullu hiperparametre uzaylarını (`num_leaves <= 2^max_depth`, sıfır-dahil `reg_alpha/reg_lambda`) grid aramasına göre çok daha verimli tarar ve tüm denemeleri SQLite veritabanına kaydederek tam izlenebilirlik sağlar.

## 3. Which Hyperparameters Were Optimized? / Hangi Hiperparametreler Optimize Edildi?
- **EN:** `n_estimators` (100–600), `learning_rate` (0.01–0.20 log), `max_depth` (-1, 4–12), conditional `num_leaves` (15–127), `min_child_samples` (10–200), `subsample` (0.7–1.0), `colsample_bytree` (0.6–1.0), conditional `reg_alpha`/`reg_lambda` (0 or 1e-5–10), and `min_split_gain` (0–0.2). Best trial `#15`: `n_est=400, lr=0.1606, depth=6, leaves=28, min_child=10, sub=0.8, col=0.8, a=1.02e-02, l=2.47e-02, gain=0.0`.
- **TR:** Ağaç sayısı (`n_estimators`), öğrenme oranı (`learning_rate`), derinlik (`max_depth`), yaprak sayısı (`num_leaves`), yaprak başına minimum örnek (`min_child_samples`), satır/sütun örnekleme (`subsample`, `colsample_bytree`), L1/L2 düzenlileştirme ve minimum bölme kazancı optimize edilmiştir. En iyi deneme `#15` olmuştur.

## 4. How Many Trials and Boosting Iterations Were Used? / Kaç Deneme ve İterasyon Kullanıldı?
- **EN:** `30` sequential TPE trials (with Trial `#0` enqueued as the TASK-16 baseline) over 3 temporal folds; selected `n_estimators = 400` boosting iterations (`1600` total trees across 4 classes).
- **TR:** 3 zamansal fold üzerinde `30` sıralı TPE denemesi (Trial `#0` TASK-16 başlangıç ayarı) yürütüldü; seçilen iterasyon sayısı `400` (`1600` toplam ağaç).

## 5. Why Did We Use Temporal CV? / Neden Zamansal Çapraz Doğrulama (Temporal CV) Kullandık?
- **EN:** Accidents occur sequentially in time (`2016–2020`). Random K-Fold would leak future weather/reporting patterns into past predictions. Expanding temporal folds (`60k->30k`, `90k->30k`, `120k->30k`) enforce strict chronology and keep outer `VALIDATION` completely untouched during hyperparameter selection.
- **TR:** Kazalar zamansal bir akış içinde gerçekleşir. Rastgele K-Fold gelecekteki hava/raporlama örüntülerini geçmişe sızdırır. Genişleyen zamansal fold'lar kronolojiyi korur ve hiperparametre seçiminde outer `VALIDATION` setini tamamen kapalı tutar.

## 6. How Did Class Weighting Affect Minority Classes? / Sınıf Ağırlıklandırma Azınlık Sınıflarını Nasıl Etkiledi?
- **EN:** Increasing `gamma` from `0.0` to `1.0` (`w_c = (N / (4*N_c))^gamma`, normalized to mean 1) lifts minority recall (Severity 1 & 4) but trades off precision/false positives. Best temporal CV weighting exponent: `0.50 (L18-03_WEIGHT_050, CV=0.3792)`.
- **TR:** `gamma` katsayısının `0.0`'dan `1.0`'a artması azınlık sınıflarının (Severity 1 ve 4) duyarlılığını (recall) artırırken yanlış pozitif (FP) maliyetini yükseltir. Zamansal CV'de seçilen en iyi `gamma`: `0.50 (L18-03_WEIGHT_050, CV=0.3792)`.

## 7. Did Synthetic Augmentation Improve Performance? / Sentetik Artırma Performansı İyileştirdi mi?
- **EN:** Under the locked Optuna hyperparameters, we compared `L18-06_SMOTENC`, `L18-07_CTGAN`, and `L18-08_ROS` at identical `161,756`-row class budgets. Best CV augmentation: `L18-08_ROS (CV=0.3744)`; best observed outer validation strategy overall: `L18-08_ROS (0.315822)` (**0.3158**).
- **TR:** Sabitlenmiş Optuna parametreleriyle eşit `161.756` satırlık bütçede SMOTENC, CTGAN Extended ve ROS karşılaştırıldı. En iyi CV artırma yöntemi: `L18-08_ROS (CV=0.3744)`; outer doğrulamada gözlenen en yüksek strateji: `L18-08_ROS (0.315822)` (**0.3158**).

## 8. Gain vs. Split Importance? / Gain ve Split Önemi Arasındaki Fark Nedir?
- **EN:** **Split importance** counts how many times a feature is used to split a node across all trees (favoring high-cardinality continuous features). **Gain importance** sums the total reduction in training log loss achieved by splits on that feature (measuring predictive contribution). Neither implies causality.
- **TR:** **Split önemi**, bir özelliğin ağaçlarda kaç kez bölme düğümü olarak kullanıldığını sayar (sürekli değişkenleri kayırabilir). **Gain önemi** ise o özelliğin sağladığı toplam kayıp (log-loss) azalmasını ölçer. İkisi de nedensellik (causality) kanıtı değildir.
