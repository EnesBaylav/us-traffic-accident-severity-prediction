# TASK-19 Presentation Notes — TabNet (EN / TR)

## 1. How Does TabNet Work? / TabNet Nasıl Çalışır?
- **EN:** TabNet is a deep neural architecture purpose-built for tabular data. It processes raw/scaled numerical features and learned categorical embeddings through sequential decision steps (`n_steps=3`), using sparsemax attention masks to select a sparse subset of features at each step and aggregating step representations into final class logits.
- **TR:** TabNet, tablosal veriler için tasarlanmış derin öğrenme mimarisidir. Sayısal öznitelikleri ve kategorik gömülmeleri (*embeddings*) sıralı karar adımlarından (`n_steps=3`) geçirir; her adımda `sparsemax` dikkat maskesiyle seyrek bir öznitelik alt kümesi seçer.

## 2. What Is Sequential Attention? / Sıralı Dikkat (Sequential Attention) Nedir?
- **EN:** At each decision step, an attentive transformer generates a sparse feature mask conditioned on the previous step's representation and a prior-scale relaxation factor (`gamma=1.3`), encouraging subsequent steps to focus on complementary features rather than repeating the same columns.
- **TR:** Her karar adımında dikkat dönüştürücüsü, önceki adımın çıktısına ve öncelik gevşetme katsayısına (`gamma=1.3`) bağlı olarak yeni bir seyrek maske üretir; böylece farklı adımlar birbirini tamamlayan özniteliklere odaklanır.

## 3. Why Did We Use Categorical Embeddings? / Neden Kategorik Gömülme (Embeddings) Kullandık?
- **EN:** Instead of 182 sparse one-hot columns, TabNet maps each of the 8 nominal features (`State`, `Weather_Condition`, `Wind_Direction`, etc.) into a dense 2D learned vector (`cat_emb_dim=2`), keeping the input compact (`35` features; `26` for No-Weather) with fold-isolated vocabularies and `0` reserved for unseen categories.
- **TR:** 182 sütunlu seyrek One-Hot yerine 8 nominal öznitelik 2 boyutlu öğrenilebilir yoğun vektörlere (`cat_emb_dim=2`) eşlenir; giriş `35` (`No-Weather` için `26`) özellikte tutulur ve `0` indeksi bilinmeyen kategoriler için ayrılır.

## 4. What Are Decision-Step Feature Masks? / Karar Adımı Öznitelik Maskeleri Nedir?
- **EN:** `explain()` returns per-sample, per-step sparse attention weights reduced back to the original 35/26 input features, showing which features the network attended to at Steps 1, 2, and 3. Attention masks provide local/global interpretability diagnostics for TASK-23, but do **not** prove causality.
- **TR:** `explain()` fonksiyonu her örnek ve her karar adımı için özgün 35/26 özniteliğe indirgenmiş seyrek dikkat ağırlıkları üretir. Bu maskeler TASK-23 açıklanabilirlik karşılaştırması için saklanmıştır ancak nedensellik kanıtı değildir.

## 5. How Many Epochs & Which Architecture Won? / Kaç Epoch ve Hangi Mimari Seçildi?
- **EN:** Both `T19-A_COMPACT` (`n_d=8, n_a=8`) and `T19-B_MEDIUM` (`n_d=16, n_a=16`) were trained for a fixed **15 epochs** (no early stopping, `batch_size=2048`, `virtual_batch_size=256`). **`T19-B_MEDIUM`** won real-only 3-fold temporal CV (`Compact=0.2752` vs. `Medium=0.2779`).
- **TR:** Hem Kompakt (`n_d=n_a=8`) hem Orta (`n_d=n_a=16`) mimari sabit **15 epoch** eğitilmiştir. Gerçek-only 3-fold zamansal CV'de **`T19-B_MEDIUM`** (`Compact=0.2752`, `Medium=0.2779`) seçilmiştir.

## 6. Weighting & Augmentation Impact / Ağırlıklandırma ve Artırmanın Etkisi
- **EN:** Explicit class-weighted CrossEntropyLoss (`exponent=0.25, 0.50`, `weights=0`) and existing augmentation (`SMOTENC`, `CTGAN Extended`, `ROS`) were tested at locked architecture. Best CV strategy: `T19-03_WEIGHT_050 (CV=0.322691)`; best outer validation strategy: `T19-04_SMOTENC (0.332220)`.
- **TR:** Açık sınıf ağırlıklı CrossEntropyLoss (`0.25, 0.50`) ve mevcut sentetik artırma/ROS stratejileri sabit mimaride karşılaştırıldı. En iyi CV stratejisi: `T19-03_WEIGHT_050 (CV=0.322691)`; en iyi doğrulama stratejisi: `T19-04_SMOTENC (0.332220)`.

## 7. Comparison with Perceptron & LightGBM / Perceptron ve LightGBM ile Karşılaştırma
- **EN:** On outer `VALIDATION`: Perceptron best = `0.2630`, Optimized LightGBM real-only = `0.3140` (best observed ROS = `0.3158`), TabNet real-only = `0.2664` (best observed = `0.3322`). Final model-family winner remains `NOT_FINALIZED` pending TASK-20 threshold/imbalance optimization and final `TEST` evaluation.
- **TR:** Outer `VALIDATION` üzerinde: Perceptron en iyi `0.2630`, Optimize LightGBM gerçek-only `0.3140` (ROS `0.3158`), TabNet gerçek-only `0.2664` (en iyi `0.3322`). Nihai model ailesi kazananı TASK-20 ve nihai `TEST` öncesi `NOT_FINALIZED` tutulmaktadır.
