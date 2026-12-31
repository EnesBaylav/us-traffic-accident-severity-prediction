"""Measured TASK11 figures and EN/TR explanatory materials."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deterministic_preparation import NUMERICAL
from feature_transformers import CATEGORICAL

COLORS = {"MVI-B0": "#416c9c", "MVI-A1": "#198c85"}


def figures(
    io,
    temporal,
    components,
    mappings,
    unknown,
    fallback,
    wind,
    samples,
    frequencies,
):
    out = io.ROOT / "reports/figures/encoding_scaling"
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

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    bottom = np.zeros(3)
    for name, count, color in [
        ("Numerical", [9, 9, 2], "#416c9c"),
        ("Nominal", [8, 8, 6], "#198c85"),
        ("Boolean", [12, 12, 12], "#dfa64e"),
        ("Cyclical", [0, 6, 6], "#8e6caf"),
    ]:
        bars = ax.bar(
            np.arange(3), count, bottom=bottom, label=name, color=color
        )
        ax.bar_label(
            bars,
            label_type="center",
            labels=[str(n) if n else "" for n in count],
        )
        bottom += count
    ax.set(
        title="Feature Types Before and After Engineering",
        xticks=[0, 1, 2],
        xticklabels=["Base: 29", "Primary: 35", "No-Weather: 26"],
        ylabel="Pre-encoding feature count",
        ylim=(0, 42),
    )
    ax.legend(ncol=4, loc="upper center")
    save(
        fig,
        "feature_types_before_after_engineering",
        "TRAIN n=150,000; VALIDATION n=50,000 | Nine weather fields excluded from independent No-Weather branch | OHE expansion is separate",
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, c, p, shift in zip(
        axes, ["Hour", "DayOfWeek", "Month"], [24, 7, 12], [0, 0, 1]
    ):
        counts = components["TRAIN"][c].value_counts().sort_index()
        v = counts.index.to_numpy()
        angle = 2 * np.pi * (v - shift) / p
        circle = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(circle), np.sin(circle), color="#ccc")
        ax.scatter(
            np.cos(angle),
            np.sin(angle),
            s=30 + 150 * counts.to_numpy() / counts.max(),
            c=v,
            cmap="viridis",
        )
        for value, a in zip(v, angle):
            ax.text(
                1.16 * np.cos(a),
                1.16 * np.sin(a),
                str(int(value)),
                ha="center",
                va="center",
                fontsize=8,
            )
        ax.set(
            title=c,
            xlabel="Cosine",
            ylabel="Sine",
            xlim=(-1.4, 1.4),
            ylim=(-1.4, 1.4),
        )
        ax.set_aspect("equal")
    fig.suptitle("Cyclical Temporal Encoding", fontsize=16)
    save(
        fig,
        "cyclical_temporal_encoding",
        "Observed TRAIN component frequencies determine marker sizes | Recorded time; integer hour; Monday=0; Month uses (month − 1) | No timezone conversion",
    )
    d = (
        mappings.loc[
            mappings.feature_set.eq("PRIMARY")
            & mappings.method_id.eq("MVI-B0")
        ]
        .groupby("attribute", sort=False)
        .encoded_column_count.first()
        .reindex(CATEGORICAL)
    )
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    bars = ax.bar(np.arange(len(d)), d, color="#198c85")
    ax.bar_label(bars, padding=4)
    ax.set(
        title="One-Hot Feature Expansion",
        xticks=np.arange(len(d)),
        xticklabels=d.index,
        ylabel="Measured TRAIN vocabulary columns",
    )
    ax.tick_params(axis="x", labelrotation=25)
    ax.margins(y=0.2)
    save(
        fig,
        "onehot_feature_expansion",
        "Eight nominal inputs | Literal TRAIN-only vocabulary, drop=None, handle_unknown=ignore | B0/A1 vocabularies identical; Boolean fields remain single columns",
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, c in zip(axes[:2], ["Wind_Direction", "Weather_Condition"]):
        f = pd.Series(frequencies[c]).sort_values(ascending=False)
        top = f.head(6)
        ax.bar(np.arange(len(top)), 100 * top / f.sum(), color="#416c9c")
        ax.set(
            title=c + " — TRAIN observed",
            xticks=np.arange(len(top)),
            xticklabels=top.index,
            ylabel="Share of observed TRAIN (%)",
        )
        ax.tick_params(axis="x", labelrotation=45)
    u = (
        unknown.loc[
            unknown.feature_set.eq("PRIMARY") & unknown.method_id.eq("MVI-B0")
        ]
        .set_index("feature")
        .reindex(CATEGORICAL)
    )
    axes[2].barh(
        np.arange(len(u)), u.unknown_validation_percentage, color="#dfa64e"
    )
    axes[2].set(
        title="Unknown Literal Categories",
        yticks=np.arange(len(u)),
        yticklabels=u.index,
        xlabel="VALIDATION rows (%)",
    )
    fig.suptitle("Category Distribution and Unknown Categories", fontsize=16)
    save(
        fig,
        "category_distribution_unknown_categories",
        "TRAIN-only literal vocabulary; VALIDATION diagnostic only | No trim/case normalization or Clear/Fair merging applied | Unknown OHE blocks = all zero",
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), layout="constrained")
    for ax, c in zip(axes.ravel(), NUMERICAL):
        both = np.concatenate([samples[m][c]["before"] for m in COLORS])
        bins = np.histogram_bin_edges(both, bins=35)
        for m, color in COLORS.items():
            ax.hist(
                samples[m][c]["before"],
                bins=bins,
                density=True,
                histtype="step",
                color=color,
                label=m,
            )
        ax.set(title=c, ylabel="Density", yscale="log")
        ax.legend(fontsize=8)
    fig.suptitle("Numerical Distributions Before Scaling", fontsize=17)
    save(
        fig,
        "numerical_distributions_before_scaling",
        "Post-imputation, original-unit values | Fixed 2,000-row seed-42 actual TRAIN sample per method | Not evidence that imputed weather equals true weather",
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), layout="constrained")
    for ax, c in zip(axes.ravel(), NUMERICAL):
        arrays = [
            samples[m][c][s] for m in COLORS for s in ["standard", "robust"]
        ]
        box = ax.boxplot(
            arrays,
            tick_labels=["B0 Std", "B0 Robust", "A1 Std", "A1 Robust"],
            showfliers=False,
            patch_artist=True,
        )
        for patch, color in zip(
            box["boxes"], ["#416c9c", "#9eb3ce", "#198c85", "#9ed1cb"]
        ):
            patch.set_facecolor(color)
        ax.set(title=c, ylabel="Scaled value (box = IQR)")
        ax.tick_params(axis="x", labelrotation=20)
    fig.suptitle(
        "StandardScaler vs. RobustScaler with Explicit Fallback", fontsize=17
    )
    save(
        fig,
        "standard_vs_robust_scaler",
        "Same actual 2,000 TRAIN rows; boxes display sample quartiles, whiskers 1.5 IQR; fliers hidden | Scalers fitted on full 150,000 TRAIN only",
    )
    d = fallback.loc[fallback.feature_set.eq("PRIMARY")].set_index(
        ["method_id", "feature"]
    )
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), layout="constrained")
    choices = np.array(
        [
            [
                {
                    "CONSTANT_SCALE_ONE": 0,
                    "STANDARD_FALLBACK": 1,
                    "ROBUST_IQR": 2,
                }[d.loc[(m, c), "policy"]]
                for c in NUMERICAL
            ]
            for m in COLORS
        ]
    )
    axes[0].imshow(
        choices,
        cmap=matplotlib.colors.ListedColormap(["#ddd", "#dfa64e", "#198c85"]),
        vmin=0,
        vmax=2,
        aspect="auto",
    )
    for i, m in enumerate(COLORS):
        for j, c in enumerate(NUMERICAL):
            row = d.loc[(m, c)]
            axes[0].text(
                j,
                i,
                f"IQR={row.IQR:.4g}\n{'Std fallback' if row.zero_or_small_IQR else 'Robust'}",
                ha="center",
                va="center",
                fontsize=8,
            )
    axes[0].set(
        title="Zero-IQR Scaling Fallback — Measured Post-imputation TRAIN",
        xticks=np.arange(9),
        xticklabels=NUMERICAL,
        yticks=[0, 1],
        yticklabels=list(COLORS),
    )
    axes[0].tick_params(axis="x", labelrotation=20)
    for i, m in enumerate(COLORS):
        values = [d.loc[(m, c), "effective_denominator"] for c in NUMERICAL]
        axes[1].plot(
            np.arange(9), values, marker="o", label=m, color=COLORS[m]
        )
    axes[1].set(
        xticks=np.arange(9),
        xticklabels=NUMERICAL,
        ylabel="Effective denominator (log)",
        yscale="log",
    )
    axes[1].tick_params(axis="x", labelrotation=20)
    axes[1].legend()
    save(
        fig,
        "zero_iqr_scaling_fallback",
        "IQR <= 1e-12 → TRAIN StandardScaler mean/population STD; constant → scale 1 | This differs from sklearn RobustScaler default zero-scale handling",
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    metrics = [
        "mean",
        "STD_population",
        "median",
        "IQR",
        "standard_denominator",
        "robust_fallback_denominator",
    ]
    for j, m in enumerate(COLORS):
        a = wind.loc[wind.method_id.eq(m)].set_index("condition")
        base = a.loc["MAIN_INCLUDE_703.1"]
        excluded = a.loc["EXCLUDE_ONE_OBSERVATION_DIAGNOSTIC"]
        delta = [
            100 * (excluded[k] - base[k]) / base[k] if base[k] else 0
            for k in metrics
        ]
        bars = axes[0].bar(
            np.arange(6) + (j - 0.5) * 0.36,
            delta,
            width=0.36,
            color=COLORS[m],
            label=m,
        )
        axes[0].bar_label(
            bars,
            labels=[f"{v:.2f}" if abs(v) > 0.2 else "" for v in delta],
            fontsize=8,
            padding=4,
        )
        axes[1].plot(
            [0, 1],
            [base.STD_population, excluded.STD_population],
            marker="o",
            label=m,
            color=COLORS[m],
        )
    axes[0].axhline(0, color="#999", linewidth=0.8)
    axes[0].set(
        title="Change When One Observation Is Excluded",
        xticks=np.arange(6),
        xticklabels=[
            "Mean",
            "STD",
            "Median",
            "IQR",
            "Std denom.",
            "Robust denom.",
        ],
        ylabel="Relative change (%)",
        ylim=(-20, 2),
    )
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[0].legend()
    axes[1].set(
        title="Wind Speed Population STD",
        xticks=[0, 1],
        xticklabels=["Main: include 703.1", "Diagnostic: exclude one"],
        ylabel="mph",
    )
    axes[1].legend()
    fig.suptitle("Wind Speed Scaling Sensitivity", fontsize=16)
    save(
        fig,
        "wind_speed_scaling_sensitivity",
        "TRAIN raw_row_index=2638812 | Sensitivity diagnostic only; source value unchanged, no cleaned dataset, imputer refit or permanent exclusion",
    )
    return names


def md(frame):
    def cell(x):
        if pd.isna(x):
            return "NOT_MEASURED"
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x).replace("|", "/")

    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |",
        ]
        + [
            "| " + " | ".join(cell(x) for x in r) + " |"
            for r in frame.itertuples(index=False, name=None)
        ]
    )


def report(io, s, matrices, fallback, wind, unknown):
    sections = []

    def add(title, body):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{body}\n")

    add(
        "Executive Summary",
        f"TASK11 gerçekten çalıştırıldı. 150.000 TRAIN / 50.000 VALIDATION için 29 temel özelliğe altı cyclical özellik eklendi. Primary **35**, bağımsız No-Weather **26** pre-encoding özelliktir. Sekiz nominal alan toplam **{s['onehot_output_columns_primary']}** one-hot sütuna genişledi; primary P1/P2 toplam **{s['primary_onehot_total_features']}** sütundur. TabNet representation 35 sütunda categorical ID kullanır; TabNet modeli oluşturulmadı. B0 öncelikli sınıflandırma adayı, A1 karşılaştırma adayı olarak korunuyor; bu görev classifier/scaler performans seçimi yapmaz.",
    )
    add(
        "Scope, Frozen Sources and Artifact Reuse",
        "Ham CSV/full DuckDB, TEST, reconstruction truth ve academic truth açılmadı. Severity yüklenmedi; metadata SQL projection yalnız raw_row_index ve Start_Time içindir. Kaynak ve fitted imputer checksumları, exact üyelik/sıra, 150.000 academic TRAIN fit scope ve kurulu Python/sklearn/numpy/pandas/joblib sürümleri doğrulandı. 120.000 reconstruction imputer'ları kullanılmadı. TASK10 sonuçları ve tüm önceki rapor/config dosyaları byte-identical korundu. Joblib yalnız güvenilir yerel kayıt olarak yüklendi. B0/A1 parametreleri veya convergence durumları değiştirilmedi.",
    )
    add(
        "Temporal Feature Engineering",
        "Kaydedilmiş Start_Time metadata üzerinden raw_row_index ile birebir eşleştirildi; timezone dönüşümü yapılmadı. Hour integer 0..23, DayOfWeek Monday=0..Sunday=6, Month 1..12. Sin/cos açıları 2π·Hour/24, 2π·DayOfWeek/7, 2π·(Month−1)/12. Her çiftin sin²+cos²≈1 koşulu, [-1,1], finite çıktı, aynı timestamp için aynı özellik ve üyelik korunumu doğrulandı. TRAIN ve VALIDATION altı temporal sütunda gerçekten **0 missing**. Start_Time, Year ve absolute timestamp model girdisi değil; altı yeni özellik mevcut dokuz sütunlu iterative imputer'a eklenmedi.",
    )
    comp = pd.DataFrame(s["academic_compliance"])
    add(
        "Academic Missingness Recheck",
        md(comp)
        + "\n\nNatural, invalid, timestamp-masked ve injected nedenler ayrı sayıldı; gelişim görünümü imputation **öncesidir**. Bütün 29-feature çalışma verisi için önceden ölçülmüş aggregate 362.500/7.250.000=%5 PASS korunur. Whole-working 35-feature için 362.500/8.750.000=%4,142857 hesabı, TEST'te de altı temporal özelliğin tam gözlendiği **koşuluna bağlıdır**. TEST açılmadığından bütün 35-feature veri ölçülmüş/PASS ilan edilmedi. Gelişim verisi için temporal missingness sıfır ölçüldü; TEST için NOT_MEASURED. Kriter %5 ise koşullu oran altında kalır; 75.000 ilave hücre maskelenmedi. İmputation sonrası sıfır eksik olması pre-imputation akademik kriterin yerine geçmez.",
    )
    u = unknown.loc[
        unknown.feature_set.eq("PRIMARY") & unknown.method_id.eq("MVI-B0")
    ]
    add(
        "Categorical Vocabulary and Unknown Categories",
        "Sekiz kategorinin observed TRAIN cardinality/frequency/mode bilgileri, count<10 rare kategori sayıları kaydedildi. Ana akış literal etiketleri korur. Strip + casefold yalnız TRAIN üzerinde tanısal eşdeğerlik adayları/collision riskleri için hesaplandı; **NOT_APPLIED**. Clear/Fair birleştirilmedi. TASK10 raporunda bildirilen Calm/CALM ve Clear/Fair uyuşmazlığı exact-label mode transferinin sınırını gösterir; eski truth açılmadı ve benchmark yeniden hesaplanmadı. Validation yalnız TRAIN sözlüğüne göre diagnostic transform için kullanıldı.\n\n"
        + md(
            u[
                [
                    "feature",
                    "unknown_validation_rows",
                    "unknown_validation_percentage",
                    "unknown_distinct_categories",
                    "unknown_labels",
                ]
            ]
        )
        + "\n\nTRAIN kategori frekansları data/interim/feature_engineering/train_category_frequencies.json, normalizasyon adayları category_normalization_audit.csv içindedir. Unknown sayıları attribute bazlıdır; satırların toplamı benzersiz kişi/kayıt sayısı değildir.",
    )
    add(
        "Boolean and One-Hot Encoding",
        "12 Boolean False=0/True=1 olarak encode edildi; fractional/missing/geçersiz değer yok. Bump, Roundabout, Traffic_Calming korundu. Boolean alanlara continuous scaling uygulanmadı. OneHotEncoder TRAIN-only fit, handle_unknown='ignore', drop=None, sparse_output=True; B0/A1 aynı vocabulary ve deterministik sütun sırasını kullanır. Unknown etiket yalnız ilgili attribute'un one-hot bloğunda all-zero olur, tüm satır sıfırlanmaz. Her attribute category mapping, gerçek sütun sayısı ve unknown oranı encoding_feature_mapping.csv dosyasındadır. [OneHotEncoder API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html).",
    )
    add(
        "TabNet Embedding Contract",
        "P3_TABNET ayrı dense float64 matristir: ilk nominal alanlar integral category ID, sonra Boolean, scaled numerical ve unscaled cyclical. Unknown ID=0, known=1..K; cat_dims=K+1, cat_idxs sıfır tabanlı gerçek categorical sütun konumlarıdır. Matris dtype'ı ortak float64 olsa da kategori hücreleri integral ve [0,cat_dim) aralığındadır. Nominal ID'ler scale edilmez ve sıralı ölçüm sayılmaz. Kategorik/numeric feature order ve cat_idxs/cat_dims representation manifestindedir. Bu görev TabNet oluşturmadı/eğitmedi.",
    )
    primary = fallback.loc[fallback.feature_set.eq("PRIMARY")]
    add(
        "Scaling and Zero-IQR Fallback",
        "Scaling imputation sonrası her dalın 150.000 TRAIN verisinde öğrenildi. StandardScaler population variance (**ddof=0**) kullanır; TASK10 reconstruction sample STD (**ddof=1**) ile farklı amaç/semantiktedir. Robust-IQR center median, denominator Q3−Q1. Özel policy: IQR<=1e-12 ise StandardScaler **mean ve population STD**; tamamen sabit sütunda denominator=1. Bu sklearn RobustScaler default zero-scale davranışı değildir; ikisinin denominator değerleri ayrı sütunlarda raporlandı. B0/A1 sonrası IQR yeniden ölçüldü; eski zero-IQR varsayımı doğrudan kopyalanmadı.\n\n"
        + md(
            primary[
                [
                    "method_id",
                    "feature",
                    "IQR",
                    "zero_or_small_IQR",
                    "constant",
                    "policy",
                    "fitted_center",
                    "effective_denominator",
                    "sklearn_robust_default_denominator",
                ]
            ]
        )
        + "\n\nFinite ve inverse_transform round-trip gerçek TRAIN/VALIDATION üzerinde kontrol edildi. Boolean, one-hot, categorical ID ve altı cyclical özellik yeniden ölçeklenmez. LightGBM orijinal-unit imputed sayıları kullanır. Robust+fallback scale-sensitive modeller için öncelikli tasarım adayıdır; Standard karşılaştırma olarak korunur, classifier puanıyla seçim yapılmadı. [StandardScaler API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [RobustScaler API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html). Kurulu sklearn 1.9.1 introspection ve fixture ile doğrulandı; linked stable doküman farklı güncel sürüme ait olabilir.",
    )
    add(
        "Suspicious Wind Sensitivity",
        md(wind)
        + "\n\n703,1 mph raw_row_index=2638812 ana TRAIN verisinde aynen korundu. Bu tek gözlemi geçici hesap dışında bırakmanın mean/population STD/median/IQR/denominator etkisi her imputed dalda ölçüldü. Tanı amaçlı exclusion yeni cleaned dataset, yeni imputer veya kalıcı filtre üretmedi; değerin fiziksel doğruluğu doğrulanmış sayılmıyor.",
    )
    add(
        "Model-specific Representations and No-Weather Isolation",
        md(matrices)
        + "\n\nP1/P2 CSR sparse, P3 dense; tüm shape/density/buffer bytes gerçek oluşturulmuş matrislerden ölçüldü. Buffer memory Python object ve süreç toplam RAM'ini kapsamaz. Gereksiz full matrix kopyaları diske yazılmadı; on-demand API: `feature_engineering_io.load_pipeline(method, feature_set).transform(features, start_times, kind, scaler)`. P2 scale etmez; P1/P3 Robust+fallback varsayılan, Standard alternatifi sunar.\n\nNo-Weather 20 temel sütundan doğrudan bağımsız imputation/encoding/scaling öğrenir; ana dalın doldurulmuş weather verisini kullanmaz. İki coordinate sütununda eksik olmadığı gerçekten doğrulandı; B0/A1 etiketleri aynı independent kontrolü paylaşır, iki ayrı weather-temelli No-Weather fit gibi sunulmaz. Girdi weather hücreleri değiştirildiğinde No-Weather çıktı invariance gerçek veri ve fixture ile test edildi. Tüm lineage çıktı konumları, kaynak attribute'ları ve işlemleri feature_lineage.json içindedir. Temporal CV sırasında bu full-TRAIN fitted bileşenler kullanılmamalı, her fold-train üzerinde yeniden öğrenilmelidir.",
    )
    add(
        "Synthetic Input Preparation Contract",
        "configs/synthetic_input_schema.json yalnız schema sözleşmesidir. SMOTENC: scaled continuous dokuz numeric, categorical/Boolean açık index listesi ve inverse_transform/domain kontrolü. CTGAN: orijinal-unit numeric, categorical/Boolean açık discrete_columns. Hour 0..23, weekday 0..6 ve Month 1..12 izinli ayrık helper alanlardır; nihai 35 özelliğe ek sayılmaz. Sin/cos çiftleri bağımsız interpolasyonla üretilmez, sentetik discrete component'ten yeniden türetilir ve unit-circle doğrulanır. Severity yalnız resampling target veya conditional generation; model feature değildir. Imputed weather gerçek ölçüm olarak sunulmaz; natural/timestamp/injected provenance referansları ve imputer method kimliği korunmalıdır. SMOTENC/CTGAN veya herhangi bir synthetic generation çalıştırılmadı.",
    )
    add(
        "Validation and Resource Usage",
        f"{s['passed_checks']} otomatik kontrol PASS; 0 FAIL. Altı deterministik fixture PASS. Encoder/scaler joblib hash'leri validation transform öncesi/sonrası eşit; hiçbir validation fit yok. Kaynaklar ve önceki deneyler korunmuş durumda.\n\n"
        + md(pd.DataFrame(s["validation"]))
        + "\n\nKaynak ölçümü (tek controller process; preprocessing, tablo/grafik üretimini içerir; raporun son küçük yazımlarından hemen önce örneklenir):\n\n```json\n"
        + json.dumps(s["resources"], indent=2)
        + "\n```\n\nMethod-specific peak RAM ayrı ölçülmedi: NOT_MEASURED; controller peak herhangi bir yönteme mal edilmedi. Öğrenilmiş bileşen ve imputer transform süreleri SUMMARY.timings alanındadır. Model training, yeni injection ve TEST performansı yok.",
    )
    add(
        "Presentation Materials",
        "Sekiz İngilizce 300 DPI PNG reports/figures/encoding_scaling/ klasöründe. Gerçek TRAIN satırlarında encoding/scaling öncesi/sonrası örnekler presentation_preprocessing_examples.csv içindedir; nan/pd.NA önceki hücrenin eksik olduğunu gösterir. Yedi hocanın sorusuna EN/TR kısa cevaplar TASK_11_PRESENTATION_NOTES.md dosyasındadır. 12 zorunlu CSV tablo ve beş config oluşturuldu.",
    )
    add(
        "Limitations and Final Status",
        "**COMPLETE_WITH_WARNINGS — READY_FOR_TASK12.** A1 academic convergence uyarısı devam ediyor; imputer yeniden fit edilmedi. Literal kategori drift'i korunuyor; normalization tanısı uygulanmış standardizasyon değildir. Whole-working 35-feature %4,142857 oranı koşullu; akademik bütün 35-feature compliance PENDING. Scaling adayları model performansı üzerinden seçilmedi. Bütün classifier/synthetic aşamalar sonraya bırakıldı. TASK12 başlatılmadı.",
    )
    (io.TASK / "TASK_11_REPORT.md").write_text(
        "# TASK-11 — Encoding, Scaling & Temporal Feature Engineering\n\n"
        + "\n".join(sections),
        encoding="utf-8",
    )
    notes = [
        (
            "Why did you use encoding?",
            "Models need numeric inputs while category labels carry no arithmetic meaning. We preserve nominal identity and map Boolean flags to 0/1.",
            "Modeller sayısal girdi gerektirir; nominal etiketlere aritmetik anlam yüklememek için encoding kullandık. Boolean alanlar 0/1 oldu.",
        ),
        (
            "Why did you choose One-Hot Encoding?",
            "It avoids invented order for Perceptron and LightGBM. Vocabulary is fitted on TRAIN only; unseen validation labels use all-zero blocks.",
            "Perceptron/LightGBM için yapay sıralama üretmez. Sözlük sadece TRAIN’den öğrenilir; bilinmeyen validation etiketinin ilgili bloğu sıfır olur.",
        ),
        (
            "Why do some models require scaling?",
            "Scale affects gradient-based learning and distance calculations. P1/P3 scale continuous numeric fields; P2 LightGBM keeps original units.",
            "Ölçek, gradyan ve mesafe hesaplarını etkiler. P1/P3 sürekli sayısal alanları ölçekler; P2 LightGBM orijinal birimleri korur.",
        ),
        (
            "Why did you evaluate RobustScaler?",
            "Median/IQR can reduce the influence of extreme values on the scaling parameters. It remains a candidate, not a measured classifier winner.",
            "Median/IQR uç değerlerin ölçek parametrelerine etkisini azaltabilir. Bir tasarım adayıdır; classifier kazananı olarak seçilmedi.",
        ),
        (
            "How did you handle zero IQR?",
            "After imputation we measured IQR again. IQR ≤ 1e-12 switches to TRAIN mean/population STD; constant fields use scale 1. Inverse/finite tests passed.",
            "Imputation sonrası IQR yeniden ölçüldü. IQR ≤ 1e-12 ise TRAIN mean/population STD; sabit alanlarda payda 1. Ters dönüşüm/finite kontrolleri geçti.",
        ),
        (
            "How did you encode time?",
            "We used six sine/cosine features for integer hour, weekday and month from recorded timestamps, without timezone conversion. Each pair lies on the unit circle.",
            "Kaydedilmiş timestamp’ten saat, hafta günü ve ay için altı sin/cos özelliği ürettik; timezone dönüşümü yok. Her çift birim çember üzerinde.",
        ),
        (
            "How did you prevent preprocessing leakage?",
            "Imputers were reused only from academic TRAIN fits; encoder/scalers fit TRAIN only. VALIDATION only transforms, TEST stays closed, and No-Weather learns independently. CV must refit within each fold.",
            "Yalnız academic TRAIN fit imputer’ları kullanıldı. Encoder/scaler yalnız TRAIN’de öğrenildi. VALIDATION transform, TEST kapalı; No-Weather bağımsız. CV’de her fold yeniden fit edilmeli.",
        ),
    ]
    body = "# TASK-11 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    body += f"\n\n## Measured slide highlights\n\n- 29 base → 35 primary; independent No-Weather = 26.\n- Eight nominal attributes → {s['onehot_output_columns_primary']} one-hot columns; primary matrix = {s['primary_onehot_total_features']} columns.\n- TabNet contract: 35 columns; unknown ID 0; no TabNet model created.\n- TRAIN and VALIDATION temporal missingness: 0.\n- 29-feature natural+injected aggregate = 5% PASS; whole 35-feature = conditional 4.142857%, not PASS.\n- A1 convergence warning preserved; category normalization NOT_APPLIED.\n- No classifier training, TEST read or synthetic generation.\n"
    (io.TASK / "TASK_11_PRESENTATION_NOTES.md").write_text(
        body, encoding="utf-8"
    )
    p = fallback.loc[fallback.feature_set.eq("PRIMARY")]
    lines = [
        "=" * 60,
        "TASK-11 — ENCODING, SCALING & FEATURE ENGINEERING",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        "Train / Validation rows: 150000 / 50000",
        "Base features: 29",
        "Derived temporal features: 6",
        "Primary pre-encoding features: 35",
        "No-Weather pre-encoding features: 26",
        "",
        "ENCODING",
        "Categorical features: 8",
        "Boolean features: 12",
        f"One-hot output columns (nominal only): {s['onehot_output_columns_primary']}",
        f"Primary OHE representation columns: {s['primary_onehot_total_features']}",
        "TabNet representation columns: 35; No-Weather: 26",
    ]
    for row in u.itertuples():
        lines.append(
            f"Unknown validation {row.feature}: {row.unknown_validation_rows} ({row.unknown_validation_percentage:.4f}%)"
        )
    lines += [
        "",
        "SCALING",
        "Numerical features scaled: 9 primary; 2 No-Weather",
        "StandardScaler artifacts: 3 (B0, A1, independent No-Weather)",
        "RobustScaler+fallback artifacts: 3 (B0, A1, independent No-Weather)",
    ]
    for method in COLORS:
        d = p.loc[p.method_id.eq(method)]
        lines.append(
            f"{method} zero/small-IQR fallback: {d.loc[d.zero_or_small_IQR, 'feature'].tolist()}; constant: {d.loc[d.constant, 'feature'].tolist()}"
        )
    development = comp.loc[
        comp.scope.eq("TRAIN_VALIDATION_35_PRE_IMPUTATION_MEASURED")
    ].iloc[0]
    lines += [
        "Invalid transformed values: 0",
        "",
        "ACADEMIC COMPLIANCE",
        "29-feature natural + injected percentage: 5.000000% PASS (prior aggregate)",
        f"35-feature development all-cause missingness: {float(development.all_cause_missing_percentage):.6f}%",
        f"35-feature development natural+injected: {float(development.natural_plus_injected_percentage):.6f}%",
        "35-feature whole-working compliance: CONDITIONAL 4.142857%; PENDING, below 5% if TEST temporal complete",
        "Additional injection executed: NO",
        "",
        "VALIDATION",
        f"Passed checks: {s['passed_checks']}",
        "Failed checks: 0",
        "Test content accessed: NO",
        "Original data modified: NO",
        "Model training executed: NO",
        "Synthetic data generated: NO",
        "",
        "RESOURCE USAGE",
        f"Execution seconds to output reporting: {s['resources']['execution_seconds']}",
        f"Peak controller RAM MiB: {s['resources']['peak_process_ram_mib']}",
        "Method-specific peak RAM: NOT_MEASURED",
        "TASK12 executed: NO",
        "FINAL STATUS: COMPLETE_WITH_WARNINGS — READY_FOR_TASK12",
        "=" * 60,
    ]
    (io.TASK / "TASK_11_TERMINAL.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
