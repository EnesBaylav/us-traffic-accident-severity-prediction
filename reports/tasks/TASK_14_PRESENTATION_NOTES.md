# TASK-14 — Presentation Notes (EN/TR)

## How does CTGAN work?

**EN:** CTGAN (Conditional Tabular GAN) models mixed-type tabular data by applying mode-specific Gaussian mixture normalization to continuous columns and one-hot encoding to discrete columns. A residual MLP Generator takes random noise plus a conditional vector and produces candidate rows, while a PacGAN Discriminator (pac=10) evaluates packs of rows under WGAN-GP loss to stabilize training and reduce mode collapse.

**TR:** CTGAN (Koşullu Tabular GAN), sürekli sütunları mod-bazlı Gauss karışımı normalizasyonuyla, ayrık sütunları one-hot kodlamayla dönüştürür. Artık (residual) MLP Üretici gürültü ve koşullu vektörden aday satırlar üretirken, PacGAN Ayırt Edici (pac=10) satır paketlerini WGAN-GP kaybıyla değerlendirerek eğitimi kararlı hale getirir ve mod çökmesini azaltır.

## Why did you use conditional generation?

**EN:** Our augmentation budget targets only minority classes Severity 1 (+2,524 Full-TRAIN) and Severity 4 (+9,232 Full-TRAIN) while keeping Severity 2 and 3 unchanged. Conditioning on Severity lets CTGAN focus sampling directly on the desired class, and we verify the actual generated Severity via bounded rejection sampling without ever overwriting labels.

**TR:** Artırma bütçemiz yalnızca azınlık sınıfları olan Severity 1 (+2.524) ve Severity 4 (+9.232) için sentetik kayıt üretip Severity 2 ve 3'ü korumaktadır. Severity üzerinden koşullu örnekleme hedef sınıfa odaklanmayı sağlar; ayrıca üretilen gerçek Severity değeri bounded rejection sampling ile doğrulanır ve etiket asla zorla değiştirilmez.

## How many epochs were used?

**EN:** We first ran a separate 3-epoch feasibility pilot on the 30,000-row Full-TRAIN fit subset (73.0s total, 24.34s/epoch) to verify CPU runtime and stability. Then all four production scopes (Full-TRAIN and Folds 1–3) trained for exactly 50 epochs (TRAINING_COMPLETED, 0 nonfinite losses). Completing 50 epochs does not by itself prove convergence or high fidelity.

**TR:** Önce 30.000 satırlık Full-TRAIN fit havuzunda 3 epoch'luk ayrı bir fizibilite pilotu (73.0 sn, epoch başı 24.34 sn) ile CPU maliyeti ve kararlılık doğrulandı. Ardından dört ana kapsamın tamamı (Full-TRAIN ve Fold 1–3) tam 50 epoch eğitildi (TRAINING_COMPLETED, 0 nonfinite loss). 50 epoch tamamlanması tek başına yakınsama veya yüksek fidelity kanıtı değildir.

## Why did you limit the fit dataset?

**EN:** Full-TRAIN has 149,999 eligible donors, which makes 50-epoch CPU GAN training prohibitively slow across four independent scopes. We enforced a predeclared 30,000-row CPU fit cap (NOT tuned on classifier performance) that preserves 100% of eligible Severity 1 and 4 donors and proportionally subsamples Severity 2 and 3 with seed 42. All 150,000 real TRAIN rows remain intact in the augmented dataset.

**TR:** Full-TRAIN 149.999 uygun donör içerdiğinden dört bağımsız kapsamda CPU üzerinde 50 epoch GAN eğitimi aşırı maliyetlidir. Model başarısına göre seçilmemiş, önceden sabitlenmiş 30.000 satırlık CPU fit sınırı uygulandı: uygun Severity 1 ve 4 kayıtlarının tamamı korundu, kalan kapasite Severity 2 ve 3 arasında oransal ve seed=42 ile dağıtıldı. Augmented sette 150.000 gerçek TRAIN kaydının tamamı korunur.

## How did you validate generated data?

**EN:** Every candidate passed multi-stage validation: (1) exact generated Severity verification, (2) finite/non-null numerical and physical bounds (only <=1e-10 float roundoff tolerance, no large clipping), (3) frozen categorical/Boolean/integral temporal domains, (4) cyclical sin/cos unit-circle checks, (5) relational support diagnostics (State bounding box, Hour/Sunrise_Sunset pairs, out-of-TRAIN-range tracking), exact duplicate checks, and frozen P1/P2/P3 representation transforms.

**TR:** Her aday çok aşamalı doğrulamadan geçirildi: (1) üretilen gerçek Severity doğrulaması, (2) sonlu/eksiksiz sayısal ve fiziksel sınırlar (yalnız <=1e-10 yuvarlama toleransı, büyük clipping yok), (3) frozen kategorik/Boolean/tamsayı zaman domainleri, (4) sin/cos birim çember kontrolleri, (5) ilişkisel destek tanıları (State koordinat kutusu, Hour/Sunrise_Sunset çiftleri, TRAIN aralığı dışı izleme), exact duplike kontrolleri ve frozen P1/P2/P3 dönüşümleri.

## What are the differences between SMOTENC and CTGAN?

**EN:** SMOTENC interpolates locally between k=5 nearest minority neighbors in scaled feature space (fast CPU runtime, exact same-seed reproducibility, relies strictly on local convex hulls). CTGAN learns a global deep generative distribution p(X, y) from original-unit mixed data using neural networks and conditional sampling (higher CPU cost, requires bounded rejection sampling, can extrapolate outside real TRAIN min/max). Full statistical fidelity and classifier utility comparisons are deferred to TASK-15 and TASK-16.

**TR:** SMOTENC ölçeklenmiş uzayda k=5 en yakın azınlık komşusu arasında yerel enterpolasyon yapar (CPU'da çok hızlıdır, yerel dışbükey zarfa bağlıdır). CTGAN ise orijinal ölçekli karma veride sinir ağlarıyla küresel bir üretken dağılım öğrenir ve koşullu örnekleme yapar (CPU maliyeti yüksektir, bounded rejection sampling gerektirir, gerçek TRAIN min/max dışına ekstrapolasyon yapabilir). Kapsamlı fidelity ve classifier utility karşılaştırmaları TASK-15 ve TASK-16'da yapılacaktır.
