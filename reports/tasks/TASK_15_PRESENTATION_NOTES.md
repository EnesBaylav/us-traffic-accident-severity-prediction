# TASK-15 — Presentation Notes (EN/TR)

## What is synthetic data fidelity?

**EN:** Synthetic data fidelity measures how closely generated records reproduce the marginal distributions, category frequencies, pairwise correlations, and structural relationships of the real reference training data.

**TR:** Sentetik veri sadakati (fidelity), üretilen kayıtların gerçek referans eğitim verisinin marjinal dağılımlarını, kategori frekanslarını, ikili korelasyonlarını ve yapısal ilişkilerini ne kadar yakından koruduğunu ölçer.

## Why did we use KS and Wasserstein Distance?

**EN:** KS statistic captures the maximum vertical gap between two empirical CDFs (scale-free, bounded in [0,1]), whereas Wasserstein Distance measures the horizontal earth-mover cost across the full distribution tail. Normalizing Wasserstein by the shared real reference STD enables fair cross-feature comparison without averaging raw mismatched physical units.

**TR:** KS istatistiği iki ampirik CDF arasındaki en büyük dikey farkı ([0,1] aralığında) ölçerken, Wasserstein Distance kuyruklar dahil tüm dağılımı kaydırma maliyetini ölçer. Ortak gerçek referans STD'si ile normalize edilmesi farklı fiziksel birimli özelliklerin adil karşılaştırılmasını sağlar.

## How did we compare categorical distributions?

**EN:** For all 8 nominal, 12 Boolean, and 3 discrete temporal helper features, we computed Total Variation Distance (TVD = 0.5 * sum(|P_real - P_synth|)) and Jensen-Shannon Distance over the category union, alongside category coverage and Boolean True-rate deltas. Temporal helpers were strictly treated as discrete categories, never continuous ordinals.

**TR:** 8 nominal, 12 Boolean ve 3 ayrık zaman yardımcısı için kategori birleşimi üzerinde Total Variation Distance (TVD) ve Jensen-Shannon Distance ile kategori kapsama ve Boolean 1-oran farkları hesaplandı. Zaman yardımcıları sürekli değil ayrık kategorik olarak değerlendirildi.

## How did we measure structural consistency?

**EN:** We evaluated Pearson & Spearman correlation difference matrices on 21 numerical+Boolean features (using common estimable pairs and preserving constant NaNs), nominal pair joint-TVD/Cramér's V, and relational support diagnostics (State-coordinate bounding boxes against both all-eligible and same-class references, unseen Hour/Sunrise_Sunset and State/Timezone pairs, calibrated against a real 80/20 TRAIN holdout).

**TR:** 21 sayısal+Boolean özellik üzerinde ortak estimable çiftlerle Pearson/Spearman korelasyon fark matrisleri, nominal çiftlerde joint-TVD/Cramér's V ve gerçek %80/%20 TRAIN holdout kalibrasyonlu ilişkisel destek tanıları (State koordinat kutusu, Hour/Sunrise_Sunset ve State/Timezone çiftleri) ölçüldü.

## Which method preserved correlations better?

**EN:** On Full-TRAIN (class-macro Pearson |ΔCorr|), SMOTENC preserved pairwise correlations substantially better (SMOTENC=0.0268 vs CTGAN Extended=0.0931), because local k-NN interpolation stays close to real joint neighborhoods while CTGAN learns global neural distributions from a 30k fit cap.

**TR:** Full-TRAIN sınıf-makro Pearson |ΔCorr| metriğinde SMOTENC ikili korelasyonları belirgin biçimde daha iyi korudu (SMOTENC=0.0268 vs CTGAN Extended=0.0931); yerel komşuluk enterpolasyonu gerçek ortak komşuluklara yakın kalırken CTGAN 30k sınırından küresel ağ dağılımı öğrenir.

## Does higher fidelity guarantee better classification?

**EN:** No. High statistical fidelity means synthetic rows resemble real training rows, but classifier generalization depends on decision-boundary support, diversity, and minority signal calibration. Therefore both frozen methods remain candidates for TASK-16 TSTR/TRTR and augmentation utility testing.

**TR:** Hayır. Yüksek istatistiksel fidelity sentetik kayıtların gerçek eğitim verisine benzediğini gösterir; ancak sınıflandırma başarısı karar sınırı desteği ve çeşitliliğe bağlıdır. Bu yüzden her iki frozen yöntem de TASK-16 utility testleri için korunur.

## What are the limitations of CTGAN and SMOTENC?

**EN:** SMOTENC relies strictly on local convex combinations of k=5 neighbors (risking minor exact repeats, bounded to observed convex hulls, and cross-state linear interpolation). CTGAN required a 30k CPU fit cap and heavy bounded rejection sampling for rare Severity 1 (shifting the accepted distribution and producing higher coordinate/state support mismatches). Neither method increases independent real minority observations (25/30/32 in folds).

**TR:** SMOTENC yalnızca k=5 yerel komşu aradeğerlemesine dayanır (gözlenen dışbükey zarfla sınırlıdır ve eyaletler arası doğrusal interpolasyon yapabilir). CTGAN ise 30k CPU fit sınırı ve nadir Severity 1 için yoğun rejection sampling gerektirmiştir (kabul dağılımını kaydırabilir ve yüksek koordinat/eyalet destek uyarısı üretebilir). Her iki yöntem de bağımsız gerçek azınlık gözlem sayısını artırmaz.
