# TASK-11 — Presentation Notes (EN/TR)

## Why did you use encoding?

**EN:** Models need numeric inputs while category labels carry no arithmetic meaning. We preserve nominal identity and map Boolean flags to 0/1.

**TR:** Modeller sayısal girdi gerektirir; nominal etiketlere aritmetik anlam yüklememek için encoding kullandık. Boolean alanlar 0/1 oldu.

## Why did you choose One-Hot Encoding?

**EN:** It avoids invented order for Perceptron and LightGBM. Vocabulary is fitted on TRAIN only; unseen validation labels use all-zero blocks.

**TR:** Perceptron/LightGBM için yapay sıralama üretmez. Sözlük sadece TRAIN’den öğrenilir; bilinmeyen validation etiketinin ilgili bloğu sıfır olur.

## Why do some models require scaling?

**EN:** Scale affects gradient-based learning and distance calculations. P1/P3 scale continuous numeric fields; P2 LightGBM keeps original units.

**TR:** Ölçek, gradyan ve mesafe hesaplarını etkiler. P1/P3 sürekli sayısal alanları ölçekler; P2 LightGBM orijinal birimleri korur.

## Why did you evaluate RobustScaler?

**EN:** Median/IQR can reduce the influence of extreme values on the scaling parameters. It remains a candidate, not a measured classifier winner.

**TR:** Median/IQR uç değerlerin ölçek parametrelerine etkisini azaltabilir. Bir tasarım adayıdır; classifier kazananı olarak seçilmedi.

## How did you handle zero IQR?

**EN:** After imputation we measured IQR again. IQR ≤ 1e-12 switches to TRAIN mean/population STD; constant fields use scale 1. Inverse/finite tests passed.

**TR:** Imputation sonrası IQR yeniden ölçüldü. IQR ≤ 1e-12 ise TRAIN mean/population STD; sabit alanlarda payda 1. Ters dönüşüm/finite kontrolleri geçti.

## How did you encode time?

**EN:** We used six sine/cosine features for integer hour, weekday and month from recorded timestamps, without timezone conversion. Each pair lies on the unit circle.

**TR:** Kaydedilmiş timestamp’ten saat, hafta günü ve ay için altı sin/cos özelliği ürettik; timezone dönüşümü yok. Her çift birim çember üzerinde.

## How did you prevent preprocessing leakage?

**EN:** Imputers were reused only from academic TRAIN fits; encoder/scalers fit TRAIN only. VALIDATION only transforms, TEST stays closed, and No-Weather learns independently. CV must refit within each fold.

**TR:** Yalnız academic TRAIN fit imputer’ları kullanıldı. Encoder/scaler yalnız TRAIN’de öğrenildi. VALIDATION transform, TEST kapalı; No-Weather bağımsız. CV’de her fold yeniden fit edilmeli.

## Measured slide highlights

- 29 base → 35 primary; independent No-Weather = 26.
- Eight nominal attributes → 155 one-hot columns; primary matrix = 182 columns.
- TabNet contract: 35 columns; unknown ID 0; no TabNet model created.
- TRAIN and VALIDATION temporal missingness: 0.
- 29-feature natural+injected aggregate = 5% PASS; whole 35-feature = conditional 4.142857%, not PASS.
- A1 convergence warning preserved; category normalization NOT_APPLIED.
- No classifier training, TEST read or synthetic generation.
