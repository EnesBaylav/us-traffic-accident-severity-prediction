# TASK-20 Presentation Notes — Imbalance & Decision Policy (EN / TR)

## 1. Weighted Augmentation Combination / Ağırlıklı Artırma Kombinasyonu
- **EN:** We trained 4 combined strategies (`I20-L01/L02` LightGBM + `I20-T01/T02` TabNet) combining existing SMOTENC/ROS augmentation with gentle post-augmentation weighting (`gamma=0.25`, normalized mean weight = 1) to address residual class imbalance without double weighting.
- **TR:** Mevcut SMOTENC ve ROS artırmalarını artırma sonrası hafif ağırlıklandırma (`gamma=0.25`, normalize ortalama=1) ile birleştiren 4 yeni strateji (16 eğitim) çalıştırılarak kalan sınıf dengesizliği test edildi.

## 2. Why Decision Policy Optimization? / Neden Karar Politikası Optimizasyonu?
- **EN:** Standard `argmax` fails on ultra-rare Severity 1 (`0.42%` TRAIN, `0.59%` VALIDATION) even when ranking ROC-AUC is `0.65–0.73`. Applying class multipliers `adjusted_c = prob_c * m_c` strictly on OOF probabilities lets us recover minority predictions while keeping original probabilities untouched for ROC-AUC/AP/LogLoss.
- **TR:** Sıralama gücü (`ROC-AUC`) yüksek olsa bile standart `argmax` çok nadir Severity 1 sınıfında sıfır tahmin üretebilmektedir. Yalnız OOF olasılıkları üzerinde sınıf çarpanları (`m1, m4`) arayarak orijinal olasılıkları bozmadan karar sınırını optimize ettik.

## 3. Minority Protection Guardrails / Azınlık Koruma Kuralları
- **EN:** To prevent false-positive explosion (like Balanced Perceptron's 10,373 FPs), any non-identity policy had to pass 7 predeclared OOF guardrails (mean & pooled F1 gain, Severity 1 F1 gain & TP > 0, per-fold FPR <= 0.01, precision >= 2x prevalence, no fold F1 drop > 0.02). Models with no passing policy fall back cleanly to Identity (`NO_ACCEPTABLE_POLICY_GAIN`).
- **TR:** Yanlış pozitif patlamasını önlemek için 7 ön-tanımlı koruma kuralı uygulandı (`FPR <= 0.01`, `Precision >= 2x prevalans`, fold F1 düşüşü `<= 0.02`). Koşulları sağlayan politika yoksa model zorlanmadan Identity (`NO_ACCEPTABLE_POLICY_GAIN`) kararına döner.

## 4. Locked Final TEST Registry / Kilitli Nihai TEST Aday Kaydı
- **EN:** Primary CV-selected candidates (`I20-L02_LGBM_ROS_W025 / P_IDENTITY (NO_ACCEPTABLE_POLICY_GAIN)`, `I20-T02_TABNET_ROS_W025 / P_IDENTITY (NO_ACCEPTABLE_POLICY_GAIN)`, `P17-06_ROS / P_IDENTITY (argmax, CV=0.2953)`), controlled references (`Dummy`, `Real B0`, `No-Weather`), and secondary development references (`L18-08_ROS`, `T19-04_SMOTENC`) are locked with SHA-256 in `configs/final_test_candidate_registry.json` for single-shot TASK-21 TEST evaluation.
- **TR:** Birincil CV-seçili adaylar, kontrollü referanslar ve ikincil geliştirme referansları SHA-256 ile `configs/final_test_candidate_registry.json` içinde kilitlendi; `TEST` seti hiç açılmadan TASK-21'e hazırlandı.
