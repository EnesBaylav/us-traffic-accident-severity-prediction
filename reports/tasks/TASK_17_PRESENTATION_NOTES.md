# TASK-17 Presentation Notes — Perceptron (EN / TR)

## 1. How Does the Multiclass Perceptron Work? / Çok Sınıflı Perceptron Nasıl Çalışır?
- **EN:** The One-vs-Rest (OvR) Perceptron learns 4 linear hyperplanes (`w_k^T x + b_k` for Severity 1–4) via mistake-driven incremental updates (`partial_fit`). At prediction time it selects `argmax_k (w_k^T x + b_k)`. It outputs raw margin-like decision scores, **not** calibrated probabilities.
- **TR:** One-vs-Rest (OvR) Perceptron, hata güdümlü artımlı güncellemeler (`partial_fit`) ile 4 doğrusal hiperdüzlem (`w_k^T x + b_k`) öğrenir ve en yüksek skoru veren sınıfı seçer. Çıktıları olasılık değil, ham karar skorlarıdır (`decision_function`).

## 2. Why Is Scaling Critical? / Ölçekleme (Scaling) Neden Kritiktir?
- **EN:** Because Perceptron updates `w <- w + eta0 * y * x` directly in feature space, unscaled features with large magnitudes (e.g., longitude or temperature) dominate gradient steps over 0/1 one-hot indicators. We compared `ROBUST_FALLBACK` vs. `STANDARD` strictly on real-only temporal CV; **`ROBUST_FALLBACK`** won.
- **TR:** Perceptron ağırlık güncellemesi (`w <- w + eta0 * y * x`) doğrudan öznitelik ölçeğine duyarlıdır. Ölçeklenmemiş büyük sayısal değişkenler 0/1 one-hot sütunlarını bastırır. Gerçek-only zamansal CV üzerinde `ROBUST_FALLBACK` ve `STANDARD` karşılaştırılmış ve **`ROBUST_FALLBACK`** seçilmiştir.

## 3. Epochs, Learning Rate (`eta0`) & Regularization (`penalty`) / Epoch, Öğrenme Oranı ve Düzenlileştirme
- **EN:** Across 12 configurations × 5 checkpoints (`1, 5, 10, 20, 30` epochs) trained incrementally with deterministic epoch-specific shuffling (`shuffle=False` internally), the best real-only temporal CV setting was **`eta0=0.01`**, **`penalty=l2`** (`alpha=0.0001`), **`epochs=20`** (Mean CV Macro F1 = **0.2931**). Perceptron loss is non-monotonic because mistake-driven updates oscillate on non-separable noisy tabular data.
- **TR:** 12 yapılandırma × 5 kontrol noktası (`1, 5, 10, 20, 30` epoch) artımlı ve deterministik karıştırmayla eğitilmiştir. En iyi zamansal CV ayarı **`eta0=0.01`**, **`penalty=l2`**, **`epochs=20`** (Ortalama CV Macro F1 = **0.2931**) olarak sabitlenmiştir. Doğrusal ayrıştırılamayan gerçek veride Perceptron kaybının monoton düşmemesi beklenen bir davranıştır.

## 4. Class Imbalance: Weighting vs. Augmentation / Sınıf Dengesizliği: Ağırlıklandırma ve Artırma
- **EN:** We compared `P17-01` (real-only), `P17-02` (sqrt weights), `P17-03` (balanced weights), `P17-04` (SMOTENC), `P17-05` (CTGAN Extended), and `P17-06` (Random Oversampling). Best validation Macro F1: **`P17-01_REAL_B0`** (**0.2630**, `+0.0000` vs. real-only). Aggressive weighting/augmentation can lift minority recall at the cost of precision/false positives — explicitly audited in the Severity 1 TP/FP table.
- **TR:** Gerçek-only, karekök ağırlık, dengeli ağırlık, SMOTENC, CTGAN Extended ve Random Oversampling aynı seçilmiş hiperparametrelerle karşılaştırılmıştır. En iyi doğrulama Macro F1: **`P17-01_REAL_B0`** (**0.2630**). Azınlık recall artışı ile yanlış pozitif (FP) artışı arasındaki denge Severity 1 TP/FP tablosunda şeffafça gösterilmiştir.
