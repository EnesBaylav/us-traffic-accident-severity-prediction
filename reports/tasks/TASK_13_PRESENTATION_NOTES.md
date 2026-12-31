# TASK-13 — Presentation Notes (EN/TR)

## Why SMOTENC instead of SMOTE?

**EN:** The 32 inputs contain nine continuous and 23 nominal/Boolean/discrete fields. SMOTENC respects categorical domains instead of continuously interpolating their codes.

**TR:** 32 giriş dokuz continuous ve 23 nominal/Boolean/ayrık alan içerir. SMOTENC kategorik kodları sürekli aradeğerle üretmek yerine domainleri korur.

## Why did we oversample only Severity 1 and 4?

**EN:** Their class-specific budgets were fixed before generation: final counts 5× and 3× real counts. Severity 2 and 3 were preserved.

**TR:** Sınıf bazlı bütçeler üretim öncesi sabitti: final counts sırasıyla gerçek sayının5 ve3 katı. Severity2/3 korundu.

## Why did we not fully balance the classes?

**EN:** We used a controlled moderate augmentation budget for later comparable experiments; no automatic majority-sized balancing or performance-based budget search.

**TR:** Sonraki kontrollü karşılaştırmalar için önceden belirlenmiş sınırlı bütçe kullandık; auto-majority balancing ve başarıya göre bütçe araması yok.

## How did we prevent synthetic data leakage?

**EN:** Each scope uses its own authorized TRAIN donors and frozen preprocessing. Evaluation datasets stay closed; full synthetic records never enter fold experiments.

**TR:** Her scope kendi yetkili TRAIN donor ve frozen preprocessing bileşenlerini kullanır. Evaluation verileri kapalı; full synthetic fold deneyine taşınmaz.

## What are the limitations of synthetic oversampling?

**EN:** It does not create independent observations. Exact duplicates and suspicious relational combinations can occur; validity is not fidelity or classifier utility. Ancestry is unavailable.

**TR:** Bağımsız yeni gözlem yaratmaz. Exact tekrar ve şüpheli ilişkisel kombinasyon olabilir; validity fidelity veya classifier utility değildir. Exact ancestry alınamadı.

## Measured slide highlights

- Full TRAIN: 150,000 real + 11,756 synthetic =161,756; class2/3 unchanged.
- Class1 synthetic 2,524; class4 synthetic 9,232.
- Fold synthetic totals: 4,160 / 5,806 / 7,716.
- Full: 6 synthetic-real exact matches; 4 repeats after first; 11,752 unique feature vectors.
- Full: 3,421 State-coordinate TRAIN bounding-box support warnings; 66 unseen hour/daylight pairs. These are diagnostic, not verified hard violations.
- No classifier training, CTGAN, evaluation-data access or claimed utility improvement.
