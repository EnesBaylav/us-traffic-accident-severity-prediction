# TASK-10 — Presentation Notes (EN/TR)

## Why did we use median imputation?

**EN:** Median provides a reproducible reference with FIT-only statistics; it concentrates missing values at one point.

**TR:** Median, yalnızca FIT'ten öğrenilen tekrarlanabilir referanstır; eksikleri tek noktada yoğunlaştırır.

## Why did we use advanced imputation?

**EN:** BayesianRidge iterative single imputation can use relations among nine numerical variables; complexity alone is not evidence of superiority.

**TR:** Dokuz sayısal değişken arasındaki ilişkileri kullanmak için; karmaşıklık üstünlük kanıtı değildir.

## How did we measure imputation accuracy?

**EN:** We fitted on 120,000 records, predicted three frozen masked views of 30,000 records, locked six prediction sets before truth, and normalized errors by observed FIT STD.

**TR:** 120.000 FIT ve 30.000 evaluation kullandık. Üç frozen maske için altı tahmin truth öncesi kilitlendi; hataları FIT observed STD ile normalize ettik.

## Which method performed better?

**EN:** A1 reduced overall Macro NRMSE by 16.86%; B0 won this fixed learner's validation Macro F1.

**TR:** A1 reconstruction'da; B0 sabit LightGBM validation Macro F1'da önde. Evrensel kazanan yok.

## What did we learn from missingness reconstruction?

**EN:** Whole-weather-block recovery is harder; categorical mode returned Calm/Clear absent from exact R3 truth labels, yielding zero accuracy.

**TR:** Tüm weather bloğunu geri kurmak daha zor; mode Calm/Clear döndürdü, R3 truth etiketlerinde bunlar yoktu ve accuracy sıfır oldu.

## How did imputation affect classification performance?

**EN:** Validation Macro F1: dummy 0.23139, B0 0.31185, A1 0.30416. Better numerical reconstruction did not produce better Macro F1.

**TR:** Validation Macro F1: dummy 0,23139; B0 0,31185; A1 0,30416. Reconstruction kazanımı Macro F1 kazanımı olmadı.

## What are the limitations?

**EN:** Pilot and academic A1 did not converge in 10 rounds; genuinely unavailable weather has no evaluated truth. One learner and one validation period do not establish a final strategy; TEST stayed closed.

**TR:** Pilot/academic A1 10 turda yakınsamadı. Gerçekten kayıp weather için ölçülebilir truth yok. Tek learner/dönem nihai stratejiyi belirlemez; TEST kapalı kaldı.

## Slide: Imputation: What We Learned

- A1: overall Macro NRMSE 1.06248 → 0.88335 (16.86% reduction).
- Whole-block recovery improves less than individual-cell recovery.
- Mode accuracy: 0 for both R3 categorical features; category vocabulary drift matters.
- B0 validation Macro F1 0.31185 > A1 0.30416.
- Valid outputs are not proof of accurate missing-weather recovery.
- A1 academic fit: 10 rounds, early stopping not reached.
- Preliminary choice depends on the objective; TEST untouched.

**TR anlatım:** İleri yöntem reconstruction hatasını azalttı; sınıflandırma kontrolünde B0 daha yüksek Macro F1 verdi. Tüm hava durumu bloğu eksikken bilgi sınırlı. Kategori sözlüğündeki zaman farkı mode sonuçlarını bozdu. Fiziksel geçerlilik ve yakınsama ayrı kontrollerdir.
