# TASK-09 Presentation Notes

## Academic Compliance

INJ-A0-WORKING29-MCAR masks exactly 124,546 unique eligible TRAIN weather numerical cells. The eligible pool is 424,324. Selection is uniform without replacement, seed 42, no feature quotas or target/Source criteria.

## Reconstruction Scenarios

R1 masks floor(10% of each feature’s eligible observed evaluation cells). R2 uses identical feature budgets with monotonic latitude weights. R3 masks all nine weather fields on floor(10% of complete eligible weather evaluation rows). Scenarios are independent. They simulate mechanisms on observed support and do not identify real MCAR/MAR or validate recovery of genuinely unavailable weather.

## Scope Caveat

PASS is limited to WORKING_DATASET_29_PRE_ENGINEERING. Six additional complete features would change the denominator to 8,750,000, leaving a conditional 75,000-cell shortfall. Actual engineered missingness is PENDING. No imputer or model was fitted.

## Why did you inject missing values?

We created controlled training-only missingness for the declared academic accounting and separate reconstruction benchmarks. Natural missingness and availability masking already existed.

Açıkça tanımlanmış akademik hesap ve bağımsız reconstruction deneyleri için yalnız TRAIN üzerinde kontrollü eksiklik oluşturduk.

## How did you reach the 5% requirement?

For 250,000 rows ×29 base features, 237,954 natural plus 124,546 injected cells equals 362,500 /7,250,000 =5%. Timestamp and benchmark masks are excluded. This is a scoped pre-engineering result.

250.000×29 hücrede 237.954 doğal ve 124.546 injected eksik toplamı tam %5 oldu. Timestamp ve benchmark maskeleri sayılmadı; bu sonuç 29 özellikli kapsam içindir.

## What is the difference between natural and artificial missingness?

Natural values were absent in source records. Controlled injection hides eligible observed measurements and keeps their truth separate. Timestamp masking reflects an availability rule.

Doğal değerler kaynakta eksikti. Injection uygun gözlenen değeri saklayarak maskeler. Timestamp masking ise erişilebilirlik kuralından doğar.

## How did you design a fair imputation comparison?

All methods will use the same chronological fit/evaluation memberships and identical scenario masks. B0 and A1 differ only in their numerical imputation branch. Reconstruction performance has not yet been measured.

Yöntemler aynı kronolojik fit/evaluation üyeliği ve aynı senaryo maskelerini kullanacak. B0/A1 yalnız sayısal imputation dalında farklı olacak; performans henüz ölçülmedi.

## How did you prevent truth leakage?

Fit/transform uses a membership-aware reader: only internal-fit members and already-masked evaluation features are returned. Truth is evaluator-only and the provided reader requires sealed predictions bound by checksums before loading truth.

Fit/transform yalnız kayıtlı özellik ve membership dosyalarını okuyabilir. Truth, checksum ile bağlı tahminler sabitlendikten sonra evaluator tarafından açılabilir.
