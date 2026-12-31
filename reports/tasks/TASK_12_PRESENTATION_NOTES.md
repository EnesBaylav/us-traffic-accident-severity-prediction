# TASK-12 — Presentation Notes (EN/TR)

## What is fitted, and where?

**EN:** Imputers, category vocabularies and numerical scalers learn only from the authorized full TRAIN or fold TRAIN. Evaluation only transforms.

**TR:** Imputer, kategori sözlüğü ve scaler yalnız yetkili full TRAIN veya fold TRAIN’den öğrenir. Evaluation yalnız transform edilir.

## Why rebuild preprocessing in each fold?

**EN:** Full-TRAIN statistics would expose future evaluation information. Fold membership and scope are enforced by the API.

**TR:** Full-TRAIN istatistikleri geleceği açığa çıkarır. API fit üyeliği ve scope’u doğrular.

## Why use original guarded fold evaluation?

**EN:** Academic masks are a training intervention. We evaluate real guarded records without applying that artificial injection.

**TR:** Academic maskeler eğitim müdahalesidir. Evaluation gerçek guarded kayıtları kullanır; yapay injection uygulanmaz.

## What did replay prove?

**EN:** All full-TRAIN P1/P2/P3 outputs matched TASK11 on actual TRAIN and VALIDATION; serialization and deterministic sample replay passed.

**TR:** Gerçek TRAIN/VALIDATION çıktıları TASK11 ile eşleşti; save/load ve deterministik replay geçti.

## What about sparse zeros and unknown embeddings?

**EN:** LightGBM requires zero_as_missing=False. TabNet unknown ID zero is valid but may not have learned an embedding.

**TR:** LightGBM zero_as_missing=False kullanmalı. TabNet unknown ID sıfır geçerlidir; embedding’in öğrenildiği varsayılamaz.

## Did we generate synthetic data or train a classifier?

**EN:** No. Real mixed-type generator input schemas and small contract fixtures only; frozen real-only preprocessors will support later augmentation comparisons.

**TR:** Hayır. Gerçek karma tipli giriş şemaları ve küçük contract fixture’ları hazırlandı. Sonraki augmentation karşılaştırmasında real-only preprocessors sabit kalacak.

## Measured cautions

- Three expanding folds: 60k/30k, 90k/30k, 120k/30k (actual timestamp-safe memberships in manifest).
- Four classes present, but fold2 evaluation has only 2 Severity=1 records.
- B0 three real folds; A1 one real fold; C0/C1 first-fold fits also verified.
- Existing A1 academic convergence warning retained; fold convergence reported separately.
- No TEST/truth access, classifier training, new injection or synthetic generation.
