# TASK-08 Presentation Notes

## Missing Value Analysis

TRAIN has 211,695 natural missing cells (4.8666%) and 566,379 timestamp-masked cells. Guarded missingness is 17.8868%. All denominators use 29 base features.

## Missingness Heatmap

Natural and guarded indicator matrices use the same seed-42 sample of 2,000 TRAIN rows. Correlations and all statistics use the full 150,000 TRAIN rows. Constant indicators have N/A correlation, not zero.

## Missingness Dendrogram

Natural and guarded views are clustered separately using average linkage and sqrt(2*(1-phi)) distance. All-observed/all-missing constant indicators are excluded and explicitly listed. Clustering describes patterns, not causality.

## Natural vs. Systematic Missingness

Timestamp availability masking is a deterministic rule. It is distinct from natural missingness and controlled experimental injection. Causes are exclusive at each row/feature cell; row-level combinations can include both causes.

## Missingness Patterns

Weather block missingness is prominent after the guard. Complete, natural-only, timestamp-only and mixed-cause rows are counted separately; incomplete records are retained.

## Train/Validation Missingness Shift

Guarded missingness is 17.8868% in TRAIN and 15.9032% in VALIDATION. Feature-level natural and guarded shifts are reported separately; fit preprocessing on TRAIN only.

## Imputation Strategy

MVI-B0 uses numeric medians and categorical modes. MVI-A1 changes only the numerical branch to iterative imputation, keeping categorical/Boolean handling fixed. No-Weather remains a control. Neither method is assumed to win.

## Controlled Missingness Experiment Design

For a whole-working 29-feature natural+injected target of 5%, 124,546 additional eligible TRAIN cells are needed. Validation/test remain unchanged. Academic compliance and reconstruction benchmarking have separate denominators and purposes.

## Imputation: What We Learned

Current findings concern missingness structure, temporal shift, block availability and reconstruction eligibility only. No imputation performance exists yet. Complete this slide with measured method comparisons after TASK10.

## Oral Defense — English and Turkish

**How much missing data do you have?**

Using 29 features, natural TRAIN missingness is 4.8666%. After availability guarding it is 17.8868%; VALIDATION is 15.9032%. These are different quantities.

29 özellikte TRAIN doğal eksikliği %4.8666. Zaman kuralı sonrası %17.8868, VALIDATION %15.9032. Nedenleri ve paydaları ayrı raporladık.

**Why did you not delete incomplete records?**

Deletion would remove many weather-block records and could alter period/source representation. We preserve rows and compare imputation with a No-Weather control.

Hava bloğu eksikliği çok sayıda kaydı etkiliyor. Silme dönem ve kaynak temsilini değiştirebilir. Satırları koruyup imputation ve No-Weather kontrolünü karşılaştıracağız.

**Why is simple mean or median imputation insufficient?**

A single center can ignore multivariate relationships and intensify dominant values. It remains a necessary baseline; its inferiority has not been demonstrated here.

Tek merkez değeri değişkenler arası ilişkileri yansıtmayabilir ve baskın değerleri yoğunlaştırabilir. Ancak baseline gereklidir; burada daha kötü olduğu gösterilmedi.

**Why do you need advanced imputation?**

We will test whether conditional numerical relationships improve reconstruction and downstream results. Extra complexity is justified only if measured benefits support it.

Sayısal ilişkilerin yeniden oluşturmayı ve sonraki sınıflandırmayı iyileştirip iyileştirmediğini test edeceğiz. İleri yöntemin üstünlüğünü varsaymıyoruz.

**How will you measure imputation accuracy?**

Use shared eligible held-out masks and separate evaluation-only truth. Compare feature-wise MAE/RMSE, declared-scale normalized errors, time and RAM; classification is a separate evaluation.

Aynı uygun hücre maskeleri ve ayrı değerlendirme gerçekleriyle özellik bazlı MAE/RMSE, açıklanmış ölçekli hata, süre ve RAM karşılaştırılacak. Sınıflandırma başarısı ayrı değerlendirilecek.

**How did you prevent data leakage during imputation?**

Fit on TRAIN/fold-train only. Exclude target, Source, timestamps and audit flags from predictors. Block future/unknown weather; keep truth outside fit/transform inputs and TEST untouched.

Fit yalnız TRAIN/fold-train üzerinde yapılacak. Hedef, Source, timestamp ve audit alanları predictor olmayacak. Future/unknown hava ve gerçek değerler girdilere sızmayacak; TEST korunacak.

No imputation, artificial masking, model fitting or claimed reconstruction scores were produced in TASK08.
