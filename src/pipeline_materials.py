"""TASK12 integration diagrams and reports; no previous analyses repeated."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import feature_engineering_io as io


def figures(out, folds, representations):
    directory = io.ROOT / "reports/figures/pipeline"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    names = []

    def save(fig, name, note):
        fig.text(0.5, -0.02, note, ha="center", fontsize=9)
        fig.savefig(directory / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    def box(ax, x, y, w, h, text, color="#e5eef7"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.015",
                facecolor=color,
                edgecolor="#657586",
            )
        )
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10
        )

    def arrow(ax, start, end, label=None):
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", color="#526475", lw=1.5),
        )
        if label:
            ax.text(
                (start[0] + end[0]) / 2,
                (start[1] + end[1]) / 2 + 0.025,
                label,
                ha="center",
                fontsize=9,
            )

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("End-to-End Preprocessing Pipeline", fontsize=19, pad=18)
    box(
        ax,
        0.02,
        0.69,
        0.18,
        0.16,
        "Explicit RAW adapter\nQuality + timestamp guard\nPrepared sources reused",
    )
    box(
        ax,
        0.27,
        0.69,
        0.18,
        0.16,
        "Authorized TRAIN only\nGuarded or existing\nacademic-injected view",
    )
    box(
        ax,
        0.52,
        0.69,
        0.19,
        0.16,
        "FIT: fresh fold-local\nimputer + vocabulary\n+ numerical scalers",
        "#d6eee8",
    )
    box(
        ax,
        0.78,
        0.69,
        0.20,
        0.16,
        "Freeze / serialize\nMembership + source SHA\nVersion + feature lineage",
        "#d6eee8",
    )
    arrow(ax, (0.20, 0.77), (0.27, 0.77))
    arrow(ax, (0.45, 0.77), (0.52, 0.77))
    arrow(ax, (0.71, 0.77), (0.78, 0.77))
    box(
        ax,
        0.02,
        0.30,
        0.20,
        0.17,
        "Real EVALUATION\nOriginal guarded view\nNo artificial injection",
        "#fff0d8",
    )
    box(
        ax,
        0.30,
        0.30,
        0.20,
        0.17,
        "TRANSFORM only\nFrozen imputation\nObserved values preserved",
        "#fff0d8",
    )
    box(
        ax,
        0.59,
        0.30,
        0.19,
        0.17,
        "One-hot / integer IDs\nBoolean 0/1\nModel-specific scaling",
        "#fff0d8",
    )
    box(
        ax,
        0.84,
        0.30,
        0.14,
        0.17,
        "P1 / P2 / P3\nMatrices\nNo classifier",
        "#fff0d8",
    )
    arrow(ax, (0.22, 0.38), (0.30, 0.38))
    arrow(ax, (0.50, 0.38), (0.59, 0.38))
    arrow(ax, (0.78, 0.38), (0.84, 0.38))
    arrow(ax, (0.88, 0.69), (0.69, 0.47), "Reuse learned state")
    box(
        ax,
        0.30,
        0.04,
        0.48,
        0.13,
        "Recorded Start_Time → six cyclical features\nNo timezone conversion; helpers never passed through imputer",
    )
    arrow(ax, (0.55, 0.17), (0.65, 0.30))
    save(
        fig,
        "end_to_end_preprocessing_pipeline",
        "FULL_TRAIN replay reuses TASK11; every FOLD_TRAIN creates fresh learned components | Target/audit metadata never predictors | TEST and truth closed",
    )
    fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
    for i, row in enumerate(folds.itertuples()):
        a = row.fit_rows
        b = row.evaluation_rows
        ax.barh(
            i,
            a,
            color="#168b84",
            label="Fold TRAIN: fit all preprocessors" if i == 0 else None,
        )
        ax.barh(
            i,
            b,
            left=a,
            color="#dfa64e",
            label="Fold EVALUATION: transform only" if i == 0 else None,
        )
        ax.text(
            a / 2, i, f"{a:,} fit", ha="center", va="center", color="white"
        )
        ax.text(a + b / 2, i, f"{b:,} evaluation", ha="center", va="center")
        ax.text(
            a + b + 1500,
            i,
            f"Minority: {row.fit_minority_support} / {row.evaluation_minority_support}",
            va="center",
            fontsize=9,
        )
    ax.set(
        title="Temporal Cross-Validation Design",
        xlabel="Chronological TRAIN row position (150,000 total)",
        yticks=[0, 1, 2],
        yticklabels=folds.fold_id,
        xlim=(0, 190000),
    )
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    save(
        fig,
        "temporal_cross_validation_design",
        "Expanding windows, 40% initial fit + three 20% periods | Timestamp ties never split | Outer VALIDATION (50k) and TEST excluded | Minority counts are support, not scores",
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    d = representations.loc[
        representations.fit_scope.eq("FULL_TRAIN")
        & representations.role.eq("FIT")
        & representations.pipeline_id.str.startswith(("P0_", "C0_"))
    ]
    labels = []
    values = []
    for _, r in d.iterrows():
        labels.append(
            ("Primary" if r.pipeline_id.startswith("P0_") else "No-Weather")
            + "\n"
            + r.representation.replace("P1_PERCEPTRON", "P1")
            .replace("P2_LIGHTGBM", "P2")
            .replace("P3_TABNET", "P3")
        )
        values.append(r["columns"])
    bars = axes[0].bar(
        np.arange(len(values)),
        values,
        color=["#416c9c", "#416c9c", "#168b84"] * 2,
    )
    axes[0].bar_label(bars, padding=4)
    axes[0].set(
        title="Measured Full-TRAIN Output Columns",
        xticks=np.arange(len(labels)),
        xticklabels=labels,
        ylabel="Actual representation columns",
        ylim=(0, 215),
    )
    axes[0].tick_params(axis="x", labelsize=9)
    axes[1].axis("off")
    for y, title, text in [
        (
            0.72,
            "P1 Perceptron",
            "Sparse OHE + Boolean 0/1\nScaled numerical + unscaled cyclical",
        ),
        (
            0.42,
            "P2 LightGBM",
            "Sparse OHE + original-unit numerical\nzero_as_missing=False; use_missing=True",
        ),
        (
            0.12,
            "P3 TabNet",
            "Dense, integral category IDs; unknown ID=0\ncat_dims includes unknown; embedding may be untrained",
        ),
    ]:
        box(axes[1], 0.04, y, 0.91, 0.20, title + "\n" + text)
    fig.suptitle("Model-Specific Data Representations", fontsize=18)
    save(
        fig,
        "model_specific_data_representations",
        "Full TRAIN expected shape replay verified; fold vocabularies learned independently and may have fewer columns | No model constructed or trained",
    )
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title(
        "Synthetic Data Integration Architecture", fontsize=19, pad=15
    )
    box(
        ax,
        0.02,
        0.41,
        0.19,
        0.22,
        "Authorized real TRAIN\nFrozen real-only imputer\nCompleted mixed types\nDiscrete time helpers",
        "#d6eee8",
    )
    box(
        ax,
        0.29,
        0.69,
        0.21,
        0.16,
        "SMOTENC input contract\nScaled continuous fields\nExplicit categorical indices",
    )
    box(
        ax,
        0.29,
        0.18,
        0.21,
        0.16,
        "CTGAN input contract\nOriginal-unit numerical\nExplicit discrete columns",
    )
    box(
        ax,
        0.57,
        0.41,
        0.18,
        0.22,
        "Future generators\nNOT EXECUTED\nSeparate target / condition",
        "#eeeeee",
    )
    box(
        ax,
        0.82,
        0.41,
        0.16,
        0.22,
        "Inverse / domain checks\nRegenerate cyclic pairs\nFrozen model transforms",
        "#fff0d8",
    )
    arrow(ax, (0.21, 0.56), (0.29, 0.77))
    arrow(ax, (0.21, 0.46), (0.29, 0.26))
    arrow(ax, (0.50, 0.77), (0.57, 0.59))
    arrow(ax, (0.50, 0.26), (0.57, 0.45))
    arrow(ax, (0.75, 0.52), (0.82, 0.52))
    box(
        ax,
        0.29,
        0.01,
        0.69,
        0.11,
        "Synthetic IDs/provenance separate from real observations; no fake source index or weather timestamp\nCompleted synthetic records bypass raw timestamp guard and imputation; TRAIN transformers remain fixed",
        "#fff0d8",
    )
    save(
        fig,
        "synthetic_data_integration_architecture",
        "Schema validation uses small fixtures only; zero synthetic training records generated | Same fold-train boundary applies to scalers, future generators and real-only transformers",
    )
    return names


def md(d):
    def val(x):
        if x is None or isinstance(x, float) and np.isnan(x):
            return "NOT_APPLICABLE"
        return f"{x:.6g}" if isinstance(x, float) else str(x).replace("|", "/")

    return "\n".join(
        [
            "| " + " | ".join(d.columns) + " |",
            "| " + " | ".join(["---"] * len(d.columns)) + " |",
        ]
        + [
            "| " + " | ".join(val(v) for v in r) + " |"
            for r in d.itertuples(index=False, name=None)
        ]
    )


def report(s, variants, representations, repro, resources):
    sections = []

    def add(title, text):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{text}\n")

    add(
        "Executive Summary",
        f"Ortak pipeline gerçekten çalıştırıldı. Dört full-TRAIN varyantı, altı gerçek fold preprocessing smoke pipeline'ı doğrulandı. B0 üç fold, A1 bir fold; C0 bağımsız No-Weather ve C1 guarded-original ayrıca ilk fold'da fit/transform edildi. Önceki analizler/grafikler/deneyler tekrar çalıştırılmadı. Full-TRAIN P0/P1/C0 TASK11 bileşenlerini kullandı; C1 ve fold'lar fresh öğrendi. {s['passed_checks']} kontrol ve 13 fixture PASS. Durum **COMPLETE_WITH_WARNINGS / READY_FOR_TASK13**; TASK13'e geçilmedi.",
    )
    add(
        "Scope and Source Integrity",
        "Yalnız manifest kayıtlı academic-injected TRAIN, original guarded TRAIN/VALIDATION, TRAIN class-support metadata, mevcut frozen maskeler ve TRAIN ile eşleşen strict incident group anahtarları kullanıldı. Ham CSV, full DuckDB, TEST, academic/reconstruction truth açılmadı. Severity yalnız TRAIN class-support ve separate generator target contract için yüklendi; hiçbir predictor listesinde yok. Önceki TASK01–11 rapor/config/kod SHA ve veri/frozen model dosya stat'ları korundu. 35-feature whole-working academic compliance mevcut conditional/PENDING durumunda kaldı. Hiçbir classifier, Optuna, SMOTENC veya CTGAN çalıştırılmadı.",
    )
    add(
        "Unified API and Stage Contracts",
        "`UnifiedPreprocessor(config, FitContext)` ile fresh instance; `.fit(PreparedBatch)` yalnız context'teki exact fit üyeliği/sırası ve doğru TRAIN rolünü kabul eder. `.transform()`, `.transform_mixed_type()`, `.transform_completed_mixed_type()`, `.save()/.load()`, `.get_feature_names()` ve `.get_fit_provenance()` kullanılır. `prepare_raw_records` mevcut deterministic_preparation.prepare adaptörüdür; raw dosya okumaz. Gerçek bu görev girdileri önceden quality/timestamp guard uygulanmış frozen kaynaklardır; bu stateless adımlar tekrar çalıştırılmaz. RAW/GUARDED/ACADEMIC_INJECTED/COMPLETED_MIXED farklı tip/stage yollarıdır. Completed mixed veri imputer veya raw timestamp guard'a geri sokulmaz. Geçersiz sütun, role, source view veya aşama açık hata üretir. Koruma workflow/API düzeyindedir; düşmanca Python koduna karşı OS sandbox iddiası değildir.",
    )
    add(
        "Pipeline Variants and Actual Fit Scope",
        md(variants)
        + "\n\nP0 primary B0 academic; P1 primary A1 academic; C0 independent No-Weather; C1 guarded-original B0 injection sensitivity. C1'in 150.000 full-TRAIN ve ilk fold gerçek fit'i yeni preprocessing öğrenimidir; TASK10/11 deneylerini yeniden çalıştırmak değildir. Validation her dalda aynı gerçek guarded kayıtlardır. Full-TRAIN artefact'ları FOLD_TRAIN factory/load scope'unda reddedilir. All-missing feature politikası explicit failure, unknown categorical OHE block=0 veya TabNet ID=0; constant/zero-IQR fallback TASK11 ile aynı.",
    )
    foldframe = pd.DataFrame(s["folds"])
    add(
        "Temporal Cross-validation Design",
        md(
            foldframe[
                [
                    "fold_id",
                    "fit_rows",
                    "evaluation_rows",
                    "fit_start",
                    "fit_end",
                    "evaluation_start",
                    "evaluation_end",
                    "fit_class_counts",
                    "evaluation_class_counts",
                    "fit_minority_support",
                    "evaluation_minority_support",
                    "strict_incident_group_overlap",
                ]
            ]
        )
        + "\n\nTRAIN içinde Start_Time + raw_row_index sıralaması; ilk yaklaşık %40 ve sonraki üç %20 blok. Boundary timestamp ties tamamen sonraki bloğa gider. Expanding fit; aynı fold'un fit/evaluation üyeleri disjoint. Farklı fold'ların geçmiş evaluation dönemleri sonraki fold'un training geçmişine girebilir; expanding-window tasarımında bu beklenir. Outer 50.000 VALIDATION ve TEST fold'larda yok. Sınıf eşiği performans görülmeden presence>=1, caution<20 olarak sabitlendi. Her iki tarafta dört sınıf mevcut; ikinci evaluation'da sınıf 1 yalnız iki kayıt, sınıf bazlı skorlar ileride yüksek oynaklık taşıyacak. Yeni fuzzy matching yapılmadı; mevcut strict candidate group kesişimleri sıfır, relaxed risk NOT_MEASURED. Reconstruction split'i değiştirilmedi.",
    )
    add(
        "Fold-level Leakage Prevention",
        "Academic fold fit yalnız TASK09 injected TRAIN'in fit üyeliği altkümesinden gelir; orijinal TRAIN ile farklı hücrelerin tam olarak mevcut 124.546 frozen mask key'i olduğu doğrulandı. Fold-mask altkümesi yalnız fit üyelerini kapsar. Fold evaluation orijinal guarded view'dur; evaluation kaydının academic kopyasında bulunan maskeler uygulanmaz. Vocabulary/scaler yalnız o fold'un imputed fit verisinde öğrenilir; diğer fold'dan kategori desteği aktarılmaz. Fit membership checksum, tarih aralığı, kaynak checksum/view, feature order ve fit scope her serialized pipeline JSON'unda bulunur. Transform ve generator schema hazırlığı öncesi/sonrası joblib state hash'leri aynı. [Preprocessing leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).",
    )
    add(
        "Representations, Shapes and Sparse Zeros",
        md(
            representations[
                [
                    "pipeline_id",
                    "role",
                    "representation",
                    "shape",
                    "dtype",
                    "format",
                    "density",
                    "measured_matrix_buffer_bytes",
                ]
            ]
        )
        + "\n\nTASK11 gerçek full-TRAIN replay: primary P1/P2=182, P3=35; No-Weather P1/P2=81, P3=26. Fold vocabulary boyutları tablodaki gerçek ölçümlerdir; 182 olması zorlanmaz. P1/P2 CSR, P3 float64 dense; kategorik hücreler integral ID'dir ve cat_idxs/cat_dims kaydedilir. Booleans 0/1, cyclical unscaled, raw timestamps/index/target/audit girdileri model listesine girmez. LightGBM için **zero_as_missing=False**, use_missing=True sözleşmesi açık; gerçek ve sparse implicit zero'lar missing değildir. [LightGBM sparse zero semantics](https://lightgbm.readthedocs.io/en/stable/Advanced-Topics.html). TabNet ID=0 geçerli olsa da known-only TRAIN'de görülmemiş unknown embedding'in öğrenildiği varsayılmaz. Şekiller/density/memory tam gerçek matrislerden ölçüldü; bellek yalnız actual matrix buffers, process toplamı değildir.",
    )
    add(
        "Full-TRAIN Replay and Serialization",
        "Tam TRAIN/VALIDATION üzerinde P0/P1/C0 çıktıları mevcut TASK11 frozen pipeline'ıyla karşılaştırıldı; tüm P1/P2/P3 replay kontrolleri geçti (mutlak tolerans 1e-12). Save/load equivalence ve deterministic exact matrix hash replay her pipeline/representation için evaluation ilk 128 kaydında ayrıca doğrulandı. Replay özetleri pipeline_reproducibility_summary.csv, sütun lineage data/interim/pipeline/feature_lineage.json içindedir. Her learned pipeline ayrı üyelik/scope doğrulanarak yüklenir; yalnız güvenilir local joblib ve uyumlu dependency sürümleri. Büyük full matrix kopyaları kaydedilmedi; doğrulama için yalnız ilk 32 evaluation kayıtlarının representation matrisleri saklandı.",
    )
    add(
        "Synthetic Generation Input Contract",
        "Her gerçek fit dalı için SMOTENC ve CTGAN karma tipli giriş görünümü oluşturulup schema kontrolünden geçirildi; bu real TRAIN view'dur, sentetik veri değildir. SMOTENC numerical TRAIN-fitted scaling, explicit nominal/Boolean categorical indices; CTGAN original-unit numeric ve explicit discrete columns kullanır. Hour/weekday/month ayrık helper'lardır; sin/cos generator girdisi yapılmaz. Severity separate Series'tir; yalnız gelecekteki CTGAN conditional adapter generator için ekleyebilir, modele taşıyamaz. Future output inverse scaling → finite/physical/domain kontrolü → discrete temporal helpers'tan cyclic türetim → frozen real-only representation akışına gider. Augmentation karşılaştırması real-only imputer/encoder/scaler durumunu değiştirmez. Synthetic namespace ayrı string ID; fake raw_row_index veya ölçüm zamanı yasak. Imputed weather ölçülmüş observation diye etiketlenmez. Bu görevde yalnız küçük unit fixture'lar synthetic-contract testinde kullanıldı; **0 sentetik eğitim kaydı** üretildi.",
    )
    add(
        "Experiment Execution Configuration",
        "experiment_execution_schema.json ortak alanları ve altı configuration-only planı içerir: B0 real-only, A1 real-only, No-Weather, guarded-original sensitivity, B0+SMOTENC, B0+CTGAN. Augmentation NONE/SMOTENC/CTGAN; model DUMMY/PERCEPTRON/LIGHTGBM/TABNET seçenekleri sözleşmedir. Tüm kombinasyonlar çalıştırılmadı. Bu görev yeni bir imputation/scaling kazananı seçmedi.",
    )
    add(
        "Validation and Resource Usage",
        md(pd.DataFrame(s["validation"]))
        + "\n\n13 davranış fixture'ı: unfitted transform, validation fit, full artifact in fold, target/audit/schema/stage rejection, evaluation injection rejection, unknown, observed preservation/zero-IQR, No-Weather invariance, save/load, synthetic roundtrip/domain rejection, generator validation-data rejection, raw adapter/double guard, invalid config/time. Kaynak kullanımı:\n\n```json\n"
        + json.dumps(s["resources"], indent=2)
        + "\n```\n\n"
        + s["resource_measurement_scope"]
        + ". Per-method peak RAM NOT_MEASURED; controller peak bir yönteme mal edilmez. Fit/setup ve transform/replay süreleri pipeline_resource_usage.csv içindedir; reused TASK11 adımlarında fit yapılmadığı açık işaretlidir.",
    )
    add(
        "Presentation Materials",
        "Dört İngilizce 300 DPI diagram reports/figures/pipeline/ altındadır: End-to-End Preprocessing Pipeline; Temporal Cross-Validation Design; Model-Specific Data Representations; Synthetic Data Integration Architecture. Fit ve transform lane'leri ayrıdır. Altı CSV tablo ve iki dilli sunum notları hazır. Yeni dosyalar/task artefact'ları checksum index ile doğrulanır; önceki grafikler yeniden çizilmedi.",
    )
    add(
        "Limitations and Final Status",
        "**COMPLETE_WITH_WARNINGS — READY_FOR_TASK13**. A1 academic max-iteration uyarısı aynen korundu; gerçek fold A1 sonucu ayrı convergence sütunundadır. Nadir sınıfın çok düşük desteği güvenilir model genelleme sonucu değildir. TEST/truth kapalı, relaxed incident risk ölçülmedi, whole-working 35-feature compliance conditional/PENDING. Smoke testler preprocessing doğruluğunu gösterir, classifier kalitesini göstermez. TASK13 başlatılmadı.",
    )
    (io.TASK / "TASK_12_REPORT.md").write_text(
        "# TASK-12 — Reproducible & Leakage-Safe Preprocessing Pipeline\n\n"
        + "\n".join(sections),
        encoding="utf-8",
    )
    notes = [
        (
            "What is fitted, and where?",
            "Imputers, category vocabularies and numerical scalers learn only from the authorized full TRAIN or fold TRAIN. Evaluation only transforms.",
            "Imputer, kategori sözlüğü ve scaler yalnız yetkili full TRAIN veya fold TRAIN’den öğrenir. Evaluation yalnız transform edilir.",
        ),
        (
            "Why rebuild preprocessing in each fold?",
            "Full-TRAIN statistics would expose future evaluation information. Fold membership and scope are enforced by the API.",
            "Full-TRAIN istatistikleri geleceği açığa çıkarır. API fit üyeliği ve scope’u doğrular.",
        ),
        (
            "Why use original guarded fold evaluation?",
            "Academic masks are a training intervention. We evaluate real guarded records without applying that artificial injection.",
            "Academic maskeler eğitim müdahalesidir. Evaluation gerçek guarded kayıtları kullanır; yapay injection uygulanmaz.",
        ),
        (
            "What did replay prove?",
            "All full-TRAIN P1/P2/P3 outputs matched TASK11 on actual TRAIN and VALIDATION; serialization and deterministic sample replay passed.",
            "Gerçek TRAIN/VALIDATION çıktıları TASK11 ile eşleşti; save/load ve deterministik replay geçti.",
        ),
        (
            "What about sparse zeros and unknown embeddings?",
            "LightGBM requires zero_as_missing=False. TabNet unknown ID zero is valid but may not have learned an embedding.",
            "LightGBM zero_as_missing=False kullanmalı. TabNet unknown ID sıfır geçerlidir; embedding’in öğrenildiği varsayılamaz.",
        ),
        (
            "Did we generate synthetic data or train a classifier?",
            "No. Real mixed-type generator input schemas and small contract fixtures only; frozen real-only preprocessors will support later augmentation comparisons.",
            "Hayır. Gerçek karma tipli giriş şemaları ve küçük contract fixture’ları hazırlandı. Sonraki augmentation karşılaştırmasında real-only preprocessors sabit kalacak.",
        ),
    ]
    text = "# TASK-12 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {a}\n\n**TR:** {b}" for q, a, b in notes
    )
    text += "\n\n## Measured cautions\n\n- Three expanding folds: 60k/30k, 90k/30k, 120k/30k (actual timestamp-safe memberships in manifest).\n- Four classes present, but fold2 evaluation has only 2 Severity=1 records.\n- B0 three real folds; A1 one real fold; C0/C1 first-fold fits also verified.\n- Existing A1 academic convergence warning retained; fold convergence reported separately.\n- No TEST/truth access, classifier training, new injection or synthetic generation.\n"
    (io.TASK / "TASK_12_PRESENTATION_NOTES.md").write_text(
        text, encoding="utf-8"
    )
    lines = [
        "=" * 60,
        "TASK-12 — PREPROCESSING PIPELINE",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        "Pipeline variants: P0_PRIMARY_B0, P1_PRIMARY_A1, C0_NO_WEATHER, C1_GUARDED_B0",
        "Full-TRAIN replay verified: YES (P0/P1/C0, TRAIN+VALIDATION, P1/P2/P3)",
        "",
        "TEMPORAL CV",
        "Number of folds: 3",
    ]
    for row in s["folds"]:
        lines.append(
            f"{row['fold_id']} fit/evaluation: {row['fit_rows']} / {row['evaluation_rows']}; minority support {row['fit_minority_support']} / {row['evaluation_minority_support']}"
        )
    lines += [
        "Four-class support: PRESENT (very rare counts; caution)",
        "Chronology verified: YES",
        "Fold-level leakage checks: PASS",
        "Real B0 fold fit/transform: 3 folds; A1: 1 fold; No-Weather / Guarded B0: first fold",
        "",
        "REPRESENTATIONS",
        "Primary OHE columns: 182 full-TRAIN; fold counts measured separately",
        "Primary TabNet columns: 35",
        "No-Weather OHE columns: 81 full-TRAIN",
        "No-Weather TabNet columns: 26",
        "",
        "SYNTHETIC CONTRACT",
        "SMOTENC input schema ready: YES",
        "CTGAN input schema ready: YES",
        "Synthetic generation executed: NO",
        "",
        "REPRODUCIBILITY",
        "Save/load equivalence: PASS",
        "Deterministic replay: PASS",
        f"Passed checks: {s['passed_checks']}",
        "Failed checks: 0",
        "Fixtures passed: 13",
        "",
        "RESOURCE USAGE",
        f"Execution seconds to final reporting: {s['resources']['execution_seconds']}",
        f"Peak controller RAM MiB: {s['resources']['peak_process_ram_mib']}",
        "Method-specific peak RAM: NOT_MEASURED",
        "",
        "TEST content accessed: NO",
        "Truth accessed: NO",
        "Classifier training executed: NO",
        "Original data modified: NO",
        "Academic35 compliance: UNCHANGED CONDITIONAL/PENDING",
        "TASK13 executed: NO",
        "FINAL STATUS: COMPLETE_WITH_WARNINGS — READY_FOR_TASK13",
        "=" * 60,
    ]
    (io.TASK / "TASK_12_TERMINAL.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
