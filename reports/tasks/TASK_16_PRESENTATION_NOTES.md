# TASK-16 Presentation Notes (EN / TR)

## 1. What is TRTR? / TRTR Nedir?
- **EN:** TRTR (*Train on Real, Test on Real*) trains the fixed LightGBM classifier on real `TRAIN` records (`U1` full 150,000 or `U4` balanced 631/class) and evaluates on the real outer guarded `VALIDATION` set (50,000 rows). It establishes the real-data performance ceiling (`U1` Macro F1 = **0.3048**, `U4` Balanced Macro F1 = **0.2050**).
- **TR:** TRTR (*Gerçekte Eğit, Gerçekte Test Et*), sabit LightGBM sınıflandırıcısını gerçek `TRAIN` kayıtlarıyla (`U1` tam 150.000 veya `U4` dengeli 631/sınıf) eğitip 50.000 gerçek guarded `VALIDATION` kaydı üzerinde değerlendirir. Gerçek veri tavanını belirler (`U1` Macro F1 = **0.3048**, `U4` Dengeli Macro F1 = **0.2050**).

## 2. What is TSTR? / TSTR Nedir?
- **EN:** TSTR (*Train on Synthetic, Test on Real*) trains the identical classifier exclusively on synthetic records (`U2/U3` 2,000/class or `U5/U6` 631/class) and evaluates on the exact same 50,000 real `VALIDATION` records. Primary runs use frozen real preprocessing (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`), complemented by strict synthetic-only preprocessing sensitivity (`S1/S2`).
- **TR:** TSTR (*Sentetikte Eğit, Gerçekte Test Et*), aynı sabit sınıflandırıcıyı yalnızca sentetik kayıtlarla (`U2/U3` 2.000/sınıf veya `U5/U6` 631/sınıf) eğitip aynı 50.000 gerçek `VALIDATION` kaydı üzerinde ölçer. Ana deneyler ortak frozen preprocessing kullanır (`TSTR_WITH_FROZEN_REAL_PREPROCESSING`); ek olarak yalnızca sentetikten öğrenilen ön işleme duyarlılığı (`S1/S2`) ayrı raporlanır.

## 3. Does synthetic data improve classification? / Sentetik veri sınıflandırmayı iyileştiriyor mu?
- **EN:** Compared to real-only `U1` (Macro F1 = **0.3048**), adding +11,756 minority rows yields: `U7_REAL_PLUS_SMOTENC` = **0.3128**, `U8_REAL_PLUS_CTGAN` = **0.3012**, and `U9_RANDOM_OVERSAMPLING` = **0.3103**. Best augmentation method: `U7_REAL_PLUS_SMOTENC` (+0.008006 (+2.63%)).
- **TR:** Yalnız gerçek veriyle eğitilen `U1` (Macro F1 = **0.3048**) ile karşılaştırıldığında +11.756 azınlık kaydı eklendiğinde sonuçlar: `U7_REAL_PLUS_SMOTENC` = **0.3128**, `U8_REAL_PLUS_CTGAN` = **0.3012**, `U9_RANDOM_OVERSAMPLING` = **0.3103**. En iyi artırma yöntemi: `U7_REAL_PLUS_SMOTENC` (+0.008006 (+2.63%)).

## 4. Which synthetic method has higher utility? / Hangi sentetik yöntemin faydası daha yüksek?
- **EN:** Under TSTR, SMOTENC achieves **0.2427** (full) / **0.2228** (balanced) vs. CTGAN **0.1710** (full) / **0.1918** (balanced). TSTR/TRTR ratios: SMOTENC `Balanced(U5/U4)=1.086418, Full(U2/U1)=0.796303`, CTGAN `Balanced(U6/U4)=0.93542, Full(U3/U1)=0.561021`.
- **TR:** TSTR altında SMOTENC **0.2427** (tam) / **0.2228** (dengeli), CTGAN ise **0.1710** (tam) / **0.1918** (dengeli) Macro F1 elde etmiştir. TSTR/TRTR oranları: SMOTENC `Balanced(U5/U4)=1.086418, Full(U2/U1)=0.796303`, CTGAN `Balanced(U6/U4)=0.93542, Full(U3/U1)=0.561021`.

## 5. Does better fidelity mean better utility? / Daha yüksek sadakat daha yüksek fayda anlamına gelir mi?
- **EN:** AGREE (SMOTENC leads both TASK-15 fidelity and TASK-16 TSTR + augmentation utility). While statistical fidelity (TASK-15) and downstream utility (TASK-16) are evaluated on separate pillars without combining them into an arbitrary composite score, comparing both reveals whether distributional closeness translates into better decision boundaries on real validation data.
- **TR:** AGREE (SMOTENC leads both TASK-15 fidelity and TASK-16 TSTR + augmentation utility). İstatistiksel sadakat (TASK-15) ile sınıflandırma faydası (TASK-16) yapay bir tek puanda birleştirilmeden ayrı ölçülür; bu karşılaştırma dağılım yakınlığının gerçek karar sınırlarına ne ölçüde yansıdığını gösterir.

## 6. Why did we compare Random Oversampling? / Neden Random Oversampling ile karşılaştırdık?
- **EN:** `U9_REAL_PLUS_RANDOM_OVERSAMPLING` uses the exact same 161,756-row class distribution (`3,155 / 101,674 / 43,079 / 13,848`) by repeating real minority rows without generating new feature combinations. It isolates whether any Macro F1 gain comes from genuine synthetic diversity or simply from shifting class priors.
- **TR:** `U9_REAL_PLUS_RANDOM_OVERSAMPLING`, yeni öznitelik kombinasyonu üretmeden gerçek azınlık satırlarını tekrarlayarak birebir aynı 161.756 satırlık sınıf dağılımını (`3.155 / 101.674 / 43.079 / 13.848`) oluşturur. Böylece Macro F1 kazancının sentetik çeşitlilikten mi yoksa sadece sınıf ağırlığı değişiminden mi kaynaklandığını ayrıştırır.

## 7. What are the limitations of the experiment? / Deneyin sınırlamaları nelerdir?
- **EN:** (1) Fixed untuned LightGBM only (no HPO, no threshold tuning, no Perceptron/TabNet); (2) Evaluation on outer `VALIDATION` (final `TEST` remains locked); (3) Primary TSTR shares real-fitted preprocessing (mitigated by `S1/S2` sensitivity); (4) Severity 1 has only 294 validation records and 631 real TRAIN records; (5) Paired bootstrap assumes i.i.d. rows despite temporal structure.
- **TR:** (1) Yalnızca sabit ve optimize edilmemiş LightGBM kullanılmıştır (HPO, eşik ayarı veya Perceptron/TabNet yok); (2) Değerlendirme outer `VALIDATION` üzerindedir (nihai `TEST` kilitlidir); (3) Ana TSTR ortak gerçek ön işlemeyi paylaşır (`S1/S2` duyarlılığı ile kontrol edilmiştir); (4) Severity 1 yalnızca 294 doğrulama ve 631 gerçek eğitim kaydına sahiptir; (5) Eşleştirilmiş bootstrap zamansal bağımlılık nedeniyle keşifseldir.
