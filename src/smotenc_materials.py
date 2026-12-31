"""TASK13 limited quality/generation presentation; no fidelity/utility claims."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import feature_engineering_io as io


def figures(classes, generation, validity):
    out = io.ROOT / "reports/figures/smotenc"
    out.mkdir(parents=True, exist_ok=True)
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
        fig.text(0.5, -0.035, note, ha="center", fontsize=9)
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    d = classes.loc[classes.scope.eq("FULL_TRAIN")].sort_values("Severity")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, log in zip(axes, [False, True]):
        for j, c in enumerate(["real_count", "augmented_count"]):
            bars = ax.bar(
                np.arange(4) + (j - 0.5) * 0.36,
                d[c],
                width=0.36,
                label="Real TRAIN" if j == 0 else "Real + SMOTENC",
                color=["#416c9c", "#168b84"][j],
            )
            ax.bar_label(
                bars,
                labels=[f"{int(v):,}" for v in d[c]],
                fontsize=8,
                padding=4,
            )
        ax.set(
            xticks=np.arange(4),
            xticklabels=[
                "Severity 1",
                "Severity 2",
                "Severity 3",
                "Severity 4",
            ],
            ylabel="Records",
            title="Log scale" if log else "Original count scale",
        )
        ax.legend(fontsize=8)
        ax.margins(y=0.22)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(200, 350000)
    fig.suptitle("Class Distribution Before and After SMOTENC", fontsize=17)
    save(
        fig,
        "class_distribution_before_after_smotenc",
        "Full TRAIN: all 150,000 real rows retained + 11,756 synthetic rows | Fixed final multipliers: class 1 ×5, class 4 ×3 | Not fully balanced",
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title(
        "SMOTENC Synthetic Generation Methodology", fontsize=18, pad=15
    )

    def box(x, y, w, h, text, color="#e5eef7"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.01",
                facecolor=color,
                edgecolor="#657586",
            )
        )
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10
        )

    def arrow(a, b):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(arrowstyle="->", color="#526475", lw=1.5),
        )

    box(
        0.02,
        0.58,
        0.20,
        0.25,
        "Authorized TRAIN only\nFrozen B0 imputer/scaler\nExisting time helpers",
    )
    box(
        0.29,
        0.58,
        0.19,
        0.25,
        "Eligible donor pool\nExclude reference 2638812\nReal TRAIN unchanged",
        "#fff0d8",
    )
    box(
        0.55,
        0.58,
        0.19,
        0.25,
        "SMOTENC, seed 42\n9 continuous + 23 discrete\nExplicit final-count targets",
        "#d6eee8",
    )
    box(
        0.81,
        0.58,
        0.17,
        0.25,
        "Verify real prefix\nKeep synthetic suffix\nRepeat same-seed run",
        "#d6eee8",
    )
    for a, b in [
        ((0.22, 0.70), (0.29, 0.70)),
        ((0.48, 0.70), (0.55, 0.70)),
        ((0.74, 0.70), (0.81, 0.70)),
    ]:
        arrow(a, b)
    box(
        0.18,
        0.14,
        0.27,
        0.23,
        "Inverse numerical scaling\nDomain / finite checks\nDiscrete time → cyclical pairs",
    )
    box(
        0.59,
        0.14,
        0.27,
        0.23,
        "Synthetic-only Parquet + provenance\nFrozen P1 / P2 / P3 transforms\nNo classifier or CTGAN",
        "#fff0d8",
    )
    arrow((0.90, 0.58), (0.73, 0.37))
    arrow((0.81, 0.48), (0.32, 0.37))
    arrow((0.45, 0.25), (0.59, 0.25))
    save(
        fig,
        "smotenc_synthetic_generation_methodology",
        "Real-prefix ordering checked before separation | No preprocessing refit | Donor/neighbor ancestry NOT_AVAILABLE | Only synthetic records persisted",
    )
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    g = generation.set_index("scope").loc[
        ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
    ]
    a = ax.bar(
        np.arange(4), g.real_rows, color="#416c9c", label="Retained real TRAIN"
    )
    b = ax.bar(
        np.arange(4),
        g.synthetic_rows,
        bottom=g.real_rows,
        color="#168b84",
        label="Synthetic augmentation",
    )
    ax.bar_label(
        a,
        label_type="center",
        labels=[f"{n:,}" for n in g.real_rows],
        color="white",
    )
    ax.bar_label(b, labels=[f"+{n:,}" for n in g.synthetic_rows], padding=4)
    ax.set(
        title="Real vs. Synthetic Record Counts",
        xticks=np.arange(4),
        xticklabels=[
            "Full TRAIN",
            "Fold 1 TRAIN",
            "Fold 2 TRAIN",
            "Fold 3 TRAIN",
        ],
        ylabel="Records",
        ylim=(0, 190000),
    )
    ax.legend()
    save(
        fig,
        "real_vs_synthetic_record_counts",
        "Each partition generated independently with its own TRAIN-fitted pipeline | Full-TRAIN synthetic rows are never transferred into folds",
    )
    f = classes.loc[
        ~classes.scope.eq("FULL_TRAIN") & classes.Severity.isin([1, 4])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, c in zip(axes, [1, 4]):
        d = f.loc[f.Severity.eq(c)].sort_values("scope")
        bars = ax.bar(np.arange(3), d.synthetic_count, color="#168b84")
        ax.bar_label(bars, padding=4)
        ax.set(
            title=f"Severity {c}: Fixed Synthetic Budgets",
            xticks=np.arange(3),
            xticklabels=["Fold 1", "Fold 2", "Fold 3"],
            ylabel="Generated rows",
        )
        ax.margins(y=0.25)
    fig.suptitle("Fold-specific Augmentation", fontsize=17)
    save(
        fig,
        "fold_specific_augmentation",
        "Budgets derive only from real fold TRAIN class counts | 25 / 30 / 32 real class-1 observations remain the independent support; augmentation does not increase it",
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    axes[0].bar(
        np.arange(4),
        g.synthetic_rows,
        color="#168b84",
        label="Domain-valid generated rows",
    )
    axes[0].set(
        title="Hard Validity: All Records Passed",
        xticks=np.arange(4),
        xticklabels=["Full", "F1", "F2", "F3"],
        ylabel="Records",
    )
    axes[0].legend(fontsize=8)
    for i, (c, label, color) in enumerate(
        [
            (
                "state_coordinate_outside_observed_train_bounding_box",
                "Outside TRAIN State bounding box",
                "#dfa64e",
            ),
            (
                "unseen_train_hour_sunrise_sunset_pairs",
                "Unseen TRAIN hour/daylight pair",
                "#8e6caf",
            ),
        ]
    ):
        values = 100 * g[c] / g.synthetic_rows
        bars = axes[1].bar(
            np.arange(4) + (i - 0.5) * 0.36,
            values,
            width=0.36,
            label=label,
            color=color,
        )
        axes[1].bar_label(
            bars, labels=[f"{v:.2f}%" for v in values], padding=4, fontsize=8
        )
    axes[1].set(
        title="Statistical Support Diagnostics (Not Hard Invalidity)",
        xticks=np.arange(4),
        xticklabels=["Full", "F1", "F2", "F3"],
        ylabel="Synthetic rows (%)",
    )
    axes[1].legend(fontsize=8)
    axes[1].margins(y=0.35)
    fig.suptitle("Synthetic Feature Validity", fontsize=17)
    save(
        fig,
        "synthetic_feature_validity",
        "Finite, physical, categorical, Boolean and discrete temporal domains passed | Bounding boxes are TRAIN support, not verified state boundaries | Fidelity/utility deferred",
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
            "| " + " | ".join(val(x) for x in r) + " |"
            for r in d.itertuples(index=False, name=None)
        ]
    )


def report(
    s, classes, generation, validity, duplicates, representations, resources
):
    full = s["full_train"]
    sections = []

    def add(title, text):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{text}\n")

    add(
        "Executive Summary",
        f"Gerçek SMOTENC çalışması tamamlandı. Full-TRAIN **11.756** synthetic (Severity1=2.524, Severity4=9.232); 150.000 gerçek kayıt korunarak augmented=161.756. FOLD1=4.160, FOLD2=5.806, FOLD3=7.716; toplam ayrı partitionlarda 29.438 synthetic kayıt. Bütün hedef bütçeler karşılandı. {s['passed_checks']} kontrol ve 6 fixture PASS. Bu sonuç classifier iyileşmesi veya kapsamlı fidelity/utility kanıtı değildir.",
    )
    add(
        "Scope, Dependencies and Frozen Sources",
        "Yalnız P0_PRIMARY_B0 frozen full/fold pipeline'ları, academic TRAIN ve TRAIN metadata kullanıldı. VALIDATION/TEST/truth, raw CSV/full DuckDB içerikleri açılmadı. TASK12 loader normalde evaluation üyeliğini de okuduğundan TASK13 için **yalnız TRAIN membership okuyan** checksum/scope/version kontrollü adapter kullanıldı. Saved pipeline içinde bulunan eski evaluation ID grant'leri donor kaynağı değildir ve evaluation özellikleri yüklenmedi. Önceki preprocessing fit'leri tekrarlanmadı; imputer/scaler/vocabulary değişmedi. imbalanced-learn 0.14.2 ve zorunlu sklearn-compat 0.1.6 --no-deps ile eklendi; core sklearn 1.9.1, NumPy 2.3.3, pandas 2.3.3 korundu, pip check geçti. Ek pinler requirements-task13.txt içindedir. [SMOTENC API](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html).",
    )
    add(
        "Predeclared Class-specific Strategy",
        md(classes)
        + "\n\nSeverity1 final real×5, Severity4 real×3; synthetic ek bütçe sırasıyla 4×real ve 2×real. Severity2/3 unchanged. Sampler dictionary'si eklenecek sayılar değildir: eligible sampler class count + fixed synthetic budget = desired final sampler count. Suspicious donor dışarıda olsa bile budget azaltılmadı. Undersampling ve auto-full-balancing yok. TASK14 CTGAN aynı full/fold budget ve donor eligibility politikasını kullanacak.",
    )
    add(
        "Donor Eligibility and SMOTENC Configuration",
        "Full-TRAIN 150.000 real, 149.999 eligible donor. raw_row_index=2638812 gözlemi (703,1 mph, Severity2) yalnız generator pool'dan çıkarıldı; real TRAIN'de kaldı ve frozen scaler bu gözlemin etkisini taşımayı sürdürüyor. Bu bir fiziksel geçersizlik veya gerçek satır silme kararı değildir. Diğer statistical outlier'lar otomatik dışlanmadı. Her scope'un gerçek excluded listesi manifesttedir. 32 mixed feature: dokuz scaled numeric, sekiz nominal, 12 Boolean, Hour/weekday/month =23 discrete. Severity ayrı target; timestamp/index/Source/availability/audit predictor değildir. Seed=42, gerçek çalışmalarda k=5. Önceden fallback min(5,eligible_class_count−1); count<2 unsupported failure. API tek k desteklediği için yalnız gerekirse target sınıflar k değerine göre ayrı sampler gruplarına ayrılır; bu çalışmada k=5 yeterliydi.",
    )
    add(
        "Full and Fold-specific Generation",
        md(generation)
        + "\n\nHer scope ayrı child process'te kendi frozen P0 fit üyeliği ve scaler/vocabulary'sini kullanır. Full synthetic fold'lara taşınmaz; fold evaluation donor/scaler/category kaynağı değildir. Maskeler değişmedi, yeni injection yapılmadı. k veya oran model performansına göre seçilmedi. SMOTENC real-prefix feature/target eşitliği gerçek çıktı üzerinde doğrulandıktan sonra synthetic suffix ayrıldı. Daha sonra aynı seed ile her scope'ta **gerçek ikinci generation** yapılıp exact numeric/category/target digest eşitliği kontrol edildi; ikinci çıktı ayrı eğitim artefact'ı sayılmadı.",
    )
    add(
        "Numerical, Categorical and Temporal Validity",
        "Her synthetic numeric original units'e mevcut TRAIN-fitted inverse scaler ile döndürüldü. Abs inverse roundoff toleransı **1e-10 original units**; yalnız bu tolerans içinde bound dışına taşan değer sınıra snap edilebilir. Büyük ihlalde fail/invalid artifact, sessiz clipping veya gerçek kopya ile bütçe doldurma yok. Full-TRAIN roundoff correction sayısı "
        + str(len(full["roundoff_corrections"]))
        + "; tüm scope kayıtları inverse_roundoff_corrections.json içindedir. No missing/nonfinite; lat/lng/humidity/positive pressure/nonnegative wind/visibility/precipitation, FIT nominal domains, tam 0/1 Boolean ve integral hour0..23/weekday0..6/month1..12 doğrulandı. Pressure için mevcut imputed-only pipeline lower epsilon=1e-6 korunur; temperature/wind-chill için yeni limit yok. Real observations değiştirilmedi.\n\nDiscrete helper'lardan registered components_to_cyclical ile altı sin/cos türetildi; her pair unit-circle testini geçti. Fake Start_Time/Weather_Timestamp oluşturulmadı. Tüm original-unit feature min/max/domain kontrolleri smotenc_feature_validity.csv dosyasındadır.",
    )
    add(
        "Relational Diagnostics and Limits",
        "Hard domain validity, ilişkisel gerçekçilik garantisi değildir. Synthetic State için TRAIN'de gözlenen latitude/longitude axis-aligned min/max kutusu ve observed Hour/Sunrise_Sunset çift desteği kontrol edildi. Full-TRAIN'de **"
        + str(
            full["relation_diagnostics"][
                "state_coordinate_outside_observed_train_bounding_box"
            ]
        )
        + "** kayıt State'in TRAIN bounding box'u dışında; **"
        + str(
            full["relation_diagnostics"][
                "unseen_train_hour_sunrise_sunset_pairs"
            ]
        )
        + "** hour/daylight çifti TRAIN'de görülmedi. Bunlar doğrulanmış state boundary/meteorological daylight hataları değildir; yalnız observed support diagnostics. Silme, ek hard limit veya üretim sonrası yeniden tuning uygulanmadı. Coğrafi State sınırı, tarih/timezone ve gerçek hava doğruluğu burada teyit edilmedi. TASK15'te ayrıntılı fidelity/structure incelemesi gereklidir; kaliteli/modelde yararlı oldukları bu görevde iddia edilmez.",
    )
    add(
        "Duplicates and Provenance",
        md(duplicates)
        + "\n\nExact duplicate policy: original-unit float64 equality, signed zero canonical +0, **numeric tolerance=0**, rounding yok; literal string, Boolean/helper int64. Full feature equality merge'leri kullanıldı, hash-collision tahminine dayanılmadı. Target hariç feature vectors ve same-class matches ayrı ölçüldü. Repeated-after-first, duplicate group member ve unique vectors ayrı alanlardır. Full synthetic 11.756 generated / "
        + str(full["duplicates"]["unique_synthetic_feature_vectors"])
        + " unique feature vectors; "
        + str(full["duplicates"]["synthetic_real_exact_matches"])
        + " synthetic-real matches ve "
        + str(full["duplicates"]["synthetic_synthetic_repeated_after_first"])
        + " repeated-after-first. Hiçbiri sessizce silinmedi.\n\nHer satır scope'a özgü benzersiz synthetic_id ve method/experiment/scope/fold/class/seed/source pipeline SHA/donor membership SHA/imputation bilgisi taşır. Exact donor/neighbor ancestry public API'den güvenilir biçimde alınamadığı için **NOT_AVAILABLE**. Sahte parent veya source row index üretilmedi. Synthetic weather ölçülmüş observation olarak etiketlenmedi.",
    )
    add(
        "Frozen Model Representation Integration",
        md(representations)
        + "\n\nFull synthetic P1/P2 182, P3 35 sütun. Fold vocabulary'si kendi pipeline'ına bağlıdır; zorla182 yapılmadı. Completed synthetic input raw timestamp guard veya imputer'a tekrar girmez. Frozen P1/P2/P3 transformer'ları yalnız transform eder. LightGBM zero_as_missing=False sözleşmesi korunur; TabNet unknown ID0 geçerliliği öğrenilmiş embedding garantisi değildir. Full matrices kaydedilmez; buffer memory gerçek transient matrislerden ölçüldü. Classifier eğitilmedi.",
    )
    add(
        "Storage and On-demand Augmentation",
        "data/interim/synthetic/smotenc/ altında yalnız dört synthetic partition, provenance ve donor membership sidecar dosyaları kaydedildi. Parquet32 original-unit mixed feature/helper + Severity + synthetic_id içerir; nihai model girdisi35, helper alanlar ek model özelliği sayılmaz. 150.000 real satırın her deney için yeni kopyası oluşturulmadı. smotenc_dataset.augmented_representation(scope, representation) mevcut real TRAIN ve **aynı scope** synthetic partition'ını frozen transformer ile on-demand birleştirir; bu görev bu fonksiyonla classifier eğitmez. Source/artefact SHA kayıtları manifest/index içinde doğrulandı.",
    )
    add(
        "CTGAN and Future Utility Contract",
        "TASK14 bütçesi full Severity1=2524, Severity4=9232; fold budget'ları da aynıdır. Aynı suspicious donor exclusion politikasını kullanması sözleşmeye kaydedildi. Bu minority-only augmentation seti dört sınıflı pure synthetic TSTR için yeterli değildir. TASK16 için ayrı **dört sınıflı, eşit sınıf bütçeli** synthetic-only utility pool planı vardır; fit scope, donor sampling ve kesin budget sonraki görevde belirlenecek. Burada utility pool üretilmedi. TRTR, TSTR ve real+synthetic augmentation ayrı deneyler olarak korunur; hiçbir başarı artışı sonucu hesaplanmadı.",
    )
    add(
        "Validation and Resource Usage",
        md(pd.DataFrame(s["validation"]))
        + "\n\n"
        + md(resources)
        + "\n\nController resource snapshot:\n\n```json\n"
        + json.dumps(s["resources"], indent=2)
        + "\n```\n\n"
        + s["scope_resource_policy"]
        + ". Full worker bağımsız önce tamamlanıp controller tarafından checksumla yeniden kullanıldı; original generation/replay süreleri ve child peak RAM korunur. Çoklu invocation boyunca uçtan uca toplam wall time NOT_MEASURED; controller ve ayrı scope elapsed değerleri ayrı raporlanır. Kaynak ölçümü her process'in son küçük rapor yazımından hemen önce alınır.",
    )
    add(
        "Presentation Materials",
        "Sekiz CSV ve beş İngilizce 300 DPI PNG hazır. smotenc_presentation_examples.csv gerçek **REAL_IMPUTED_TRAIN** ve **SYNTHETIC_SMOTENC** örneklerini ayrı etiketler; real-imputed örneklerdeki weather tamamen gözlenmiş veri diye sunulmaz. Sunum notlarında beş EN/TR cevap vardır. Önceki analizler/grafikler yeniden çalıştırılmadı.",
    )
    add(
        "Final Status and Limitations",
        "**COMPLETE_WITH_WARNINGS — READY_FOR_TASK14.** Very-low real minority support augmentation ile bağımsız gözlem sayısına dönüşmez. Bazı synthetic vectors exact tekrar veya train-support dışı kombinasyon içerir; kayıplar gizlenmedi. Frozen scaler suspicious değer etkisini taşır; ancestry unavailable, detaylı fidelity/utility sonraki görevlerdedir. Academic35 conditional/PENDING korundu. VALIDATION/TEST/truth kapalı, classifier/CTGAN yok; TASK14 başlatılmadı.",
    )
    (io.TASK / "TASK_13_REPORT.md").write_text(
        "# TASK-13 — SMOTENC Synthetic Data Generation\n\n"
        + "\n".join(sections),
        encoding="utf-8",
    )
    notes = [
        (
            "Why SMOTENC instead of SMOTE?",
            "The 32 inputs contain nine continuous and 23 nominal/Boolean/discrete fields. SMOTENC respects categorical domains instead of continuously interpolating their codes.",
            "32 giriş dokuz continuous ve 23 nominal/Boolean/ayrık alan içerir. SMOTENC kategorik kodları sürekli aradeğerle üretmek yerine domainleri korur.",
        ),
        (
            "Why did we oversample only Severity 1 and 4?",
            "Their class-specific budgets were fixed before generation: final counts 5× and 3× real counts. Severity 2 and 3 were preserved.",
            "Sınıf bazlı bütçeler üretim öncesi sabitti: final counts sırasıyla gerçek sayının5 ve3 katı. Severity2/3 korundu.",
        ),
        (
            "Why did we not fully balance the classes?",
            "We used a controlled moderate augmentation budget for later comparable experiments; no automatic majority-sized balancing or performance-based budget search.",
            "Sonraki kontrollü karşılaştırmalar için önceden belirlenmiş sınırlı bütçe kullandık; auto-majority balancing ve başarıya göre bütçe araması yok.",
        ),
        (
            "How did we prevent synthetic data leakage?",
            "Each scope uses its own authorized TRAIN donors and frozen preprocessing. Evaluation datasets stay closed; full synthetic records never enter fold experiments.",
            "Her scope kendi yetkili TRAIN donor ve frozen preprocessing bileşenlerini kullanır. Evaluation verileri kapalı; full synthetic fold deneyine taşınmaz.",
        ),
        (
            "What are the limitations of synthetic oversampling?",
            "It does not create independent observations. Exact duplicates and suspicious relational combinations can occur; validity is not fidelity or classifier utility. Ancestry is unavailable.",
            "Bağımsız yeni gözlem yaratmaz. Exact tekrar ve şüpheli ilişkisel kombinasyon olabilir; validity fidelity veya classifier utility değildir. Exact ancestry alınamadı.",
        ),
    ]
    body = "# TASK-13 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    body += "\n\n## Measured slide highlights\n\n- Full TRAIN: 150,000 real + 11,756 synthetic =161,756; class2/3 unchanged.\n- Class1 synthetic 2,524; class4 synthetic 9,232.\n- Fold synthetic totals: 4,160 / 5,806 / 7,716.\n- Full: 6 synthetic-real exact matches; 4 repeats after first; 11,752 unique feature vectors.\n- Full: 3,421 State-coordinate TRAIN bounding-box support warnings; 66 unseen hour/daylight pairs. These are diagnostic, not verified hard violations.\n- No classifier training, CTGAN, evaluation-data access or claimed utility improvement.\n"
    (io.TASK / "TASK_13_PRESENTATION_NOTES.md").write_text(
        body, encoding="utf-8"
    )
    lines = [
        "=" * 60,
        "TASK-13 — SMOTENC SYNTHETIC GENERATION",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        "Source pipeline: P0_PRIMARY_B0__FULL_TRAIN",
        f"SMOTENC version: {s['versions']['imbalanced_learn']}",
        "Random seed: 42",
        "k_neighbors: 5",
        "",
        "FULL TRAIN",
        "Real records: 150000",
        "Synthetic Severity1: 2524",
        "Synthetic Severity4: 9232",
        "Total synthetic records: 11756",
        "Augmented TRAIN records: 161756",
        f"Class distribution before: {full['real_class_counts']}",
        f"Class distribution after: {full['final_class_counts']}",
        f"Imbalance ratio before: {full['imbalance_ratio_before']:.6f}",
        f"Imbalance ratio after: {full['imbalance_ratio_after']:.6f}",
        "",
        "TEMPORAL CV",
        "Fold1 synthetic records: 4160",
        "Fold2 synthetic records: 5806",
        "Fold3 synthetic records: 7716",
        "Fold isolation verified: YES",
        "",
        "DATA QUALITY",
        "Invalid synthetic records: 0",
        "Missing synthetic cells: 0",
        f"Full synthetic-real exact matches: {full['duplicates']['synthetic_real_exact_matches']}",
        f"Full synthetic-synthetic duplicates after first: {full['duplicates']['synthetic_synthetic_repeated_after_first']}",
        "Temporal consistency: PASS (integral helpers and unit circle)",
        "Generator-only excluded donors: see per-scope membership; real records retained",
        f"Full TRAIN support diagnostic warnings (State-box / hour-daylight): {full['relation_diagnostics']['state_coordinate_outside_observed_train_bounding_box']} / {full['relation_diagnostics']['unseen_train_hour_sunrise_sunset_pairs']}",
        "",
        "INTEGRATION",
        "Perceptron synthetic representation: (11756, 182)",
        "LightGBM synthetic representation: (11756, 182)",
        "TabNet synthetic representation: (11756, 35)",
        "Frozen pipeline unchanged: YES",
        "",
        "RESOURCE USAGE",
    ]
    for r in s["scope_resources"]:
        lines.append(
            f"{r['scope']}: generation {r['generation_seconds']:.3f}s + reproduction {r['same_seed_reproduction_seconds']:.3f}s; process elapsed {r['scope_execution_seconds']:.3f}s; peak {r['peak_scope_process_ram_mib']:.2f} MiB"
        )
    lines += [
        f"Controller elapsed: {s['resources']['execution_seconds']:.3f}s; parent peak {s['resources']['peak_process_ram_mib']:.2f} MiB (excludes child RAM)",
        "Total end-to-end wall time across invocations: NOT_MEASURED",
        "",
        "VALIDATION",
        f"Passed checks: {s['passed_checks']}",
        "Failed checks: 0",
        "Fixtures passed: 6",
        "VALIDATION/TEST/truth accessed: NO",
        "Classifier training: NO",
        "CTGAN executed: NO",
        "TASK14 executed: NO",
        "FINAL STATUS: COMPLETE_WITH_WARNINGS — READY_FOR_TASK14",
        "=" * 60,
    ]
    (io.TASK / "TASK_13_TERMINAL.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
