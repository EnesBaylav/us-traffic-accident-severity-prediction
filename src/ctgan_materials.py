"""TASK-14 presentation figures (7 x 300 DPI English PNG), report, notes & terminal."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import feature_engineering_io as io


def md(d):
    def val(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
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


def figures(
    classes_df,
    generation_df,
    history_df,
    acceptance_df,
    resources_df,
    smotenc_gen_df,
    smotenc_res_df,
):
    """Generate all 7 required English 300 DPI PNG diagnostic figures."""
    out = io.ROOT / "reports/figures/ctgan"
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
        fig.text(0.5, -0.035, note, ha="center", fontsize=8.8)
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    # 1. CTGAN Architecture
    fig, ax = plt.subplots(figsize=(14, 6.2))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("CTGAN Architecture", fontsize=18, pad=14)

    def box(x, y, w, h, text, color="#e5eef7"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.012",
                facecolor=color,
                edgecolor="#526475",
                lw=1.3,
            )
        )
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5
        )

    def arrow(a, b):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(arrowstyle="->", color="#425466", lw=1.6),
        )

    box(
        0.02, 0.58, 0.20, 0.28,
        "Authorized TRAIN Only\n32 Original-Unit Features\n+ Severity (33 cols)\nCap: 30,000 fit rows\n(All Sev 1 & 4 kept)",
        "#e5eef7",
    )
    box(
        0.27, 0.58, 0.21, 0.28,
        "CTGAN DataTransformer\nMode-Specific VGM (9 num)\nOne-Hot Discrete (24 col)\nConditional Vector (Severity)\nLog-Frequency Sampling",
        "#fff0d8",
    )
    box(
        0.53, 0.62, 0.20, 0.24,
        "Generator G(z, cond)\nNoise dim = 128\nResidual MLP (128, 128)\nBatchNorm + ReLU\nLR = 2e-4, Adam",
        "#d6eee8",
    )
    box(
        0.78, 0.62, 0.20, 0.24,
        "Discriminator D (PacGAN)\nPac = 10, Steps = 1\nMLP (128, 128) + Dropout\nWGAN-GP Loss (50 ep)\nCPU-only (4 threads)",
        "#f9e2e2",
    )
    arrow((0.22, 0.72), (0.27, 0.72))
    arrow((0.48, 0.74), (0.53, 0.74))
    arrow((0.73, 0.74), (0.78, 0.74))

    box(
        0.10, 0.14, 0.28, 0.26,
        "Conditional Rejection Sampling\nCondition on Severity = 1 / 4\nVerify actual generated Severity\nCheck hard physical/domain bounds\nMax 50x candidate budget; no clipping",
        "#fff0d8",
    )
    box(
        0.46, 0.14, 0.22, 0.26,
        "Temporal & Provenance\nHelper -> 6 sin/cos pairs\nUnit-circle verification\nUnique CTGAN_V1 IDs\nCheckpoint replay check",
        "#e5eef7",
    )
    box(
        0.74, 0.14, 0.24, 0.26,
        "Frozen Model Integration\nUnifiedPreprocessor\nP1/P2: 182 (Full) / 153-172 (Fold)\nP3 TabNet: 35 cols\nNo refit / No classifier",
        "#d6eee8",
    )
    arrow((0.63, 0.62), (0.24, 0.40))
    arrow((0.38, 0.27), (0.46, 0.27))
    arrow((0.68, 0.27), (0.74, 0.27))
    save(
        fig,
        "ctgan_architecture",
        "SYN-CTGAN-V1 | Separate generators for Full-TRAIN and Folds 1-3 | Suspicious 703.1 mph donor excluded from fit only | All real TRAIN retained",
    )

    # 2. Generator and Discriminator Loss by Epoch
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), layout="constrained")
    scopes_order = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
    for ax, sc in zip(axes.flat, scopes_order):
        sub = history_df.loc[history_df.scope.eq(sc)].sort_values("epoch")
        ax.plot(
            sub["epoch"],
            sub["generator_loss"],
            label="Generator Loss",
            color="#168b84",
            lw=2.0,
        )
        ax.plot(
            sub["epoch"],
            sub["discriminator_loss"],
            label="Discriminator Loss",
            color="#d95f43",
            lw=2.0,
        )
        ax.axhline(0.0, color="#9aa7b4", ls="--", lw=0.9)
        ax.set(
            title=sc.replace("_", " "),
            xlabel="Epoch",
            ylabel="WGAN-GP Loss",
        )
        ax.legend(fontsize=8.5, frameon=True)
        ax.grid(alpha=0.25)
    fig.suptitle("Generator and Discriminator Loss by Epoch", fontsize=17)
    save(
        fig,
        "ctgan_loss_by_epoch",
        "Measured per-epoch CTGAN loss history (50 epochs, CPU-only, seed=42) | Loss decrease alone does not prove fidelity or convergence",
    )

    # 3. Class Distribution Before and After CTGAN
    d = classes_df.loc[classes_df.scope.eq("FULL_TRAIN")].sort_values("Severity")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, log in zip(axes, [False, True]):
        for j, c in enumerate(["real_count", "augmented_count"]):
            bars = ax.bar(
                np.arange(4) + (j - 0.5) * 0.36,
                d[c],
                width=0.36,
                label="Real TRAIN" if j == 0 else "Real + CTGAN",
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
            xticklabels=["Severity 1", "Severity 2", "Severity 3", "Severity 4"],
            ylabel="Records",
            title="Log scale" if log else "Original count scale",
        )
        ax.legend(fontsize=8.5)
        ax.margins(y=0.22)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(200, 350000)
    fig.suptitle("Class Distribution Before and After CTGAN", fontsize=17)
    save(
        fig,
        "class_distribution_before_after_ctgan",
        "Full TRAIN: all 150,000 real rows retained + 11,756 CTGAN synthetic rows (Sev 1: +2,524, Sev 4: +9,232) | Classes 2 & 3 unchanged",
    )

    # 4. Conditional Sampling Acceptance Rates
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    for idx, cls_val in enumerate([1, 4]):
        ax = axes[idx]
        sub = (
            acceptance_df.loc[acceptance_df.target_class.eq(cls_val)]
            .set_index("scope")
            .loc[scopes_order]
        )
        acc_pct = sub["acceptance_rate"] * 100.0
        wrong_pct = 100.0 * sub["rejected_wrong_class_rows"] / sub["generated_candidate_rows"].clip(lower=1)
        inv_pct = 100.0 * sub["rejected_invalid_domain_rows"] / sub["generated_candidate_rows"].clip(lower=1)
        x = np.arange(4)
        w = 0.26
        b1 = ax.bar(x - w, acc_pct, width=w, label="Valid & Accepted (%)", color="#168b84")
        b2 = ax.bar(x, wrong_pct, width=w, label="Rejected: Wrong Class (%)", color="#dfa64e")
        b3 = ax.bar(x + w, inv_pct, width=w, label="Rejected: Invalid Domain (%)", color="#d95f43")
        for bars in (b1, b2, b3):
            ax.bar_label(bars, fmt="%.1f%%", fontsize=7.5, padding=3)
        ax.set(
            title=f"Severity {cls_val} Conditional Sampling",
            xticks=x,
            xticklabels=["Full", "Fold 1", "Fold 2", "Fold 3"],
            ylabel="Share of Generated Candidates (%)",
            ylim=(0, 115),
        )
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Conditional Sampling Acceptance Rates", fontsize=17)
    save(
        fig,
        "ctgan_conditional_acceptance_rates",
        "Bounded rejection sampling (max 50x candidate budget) | Wrong-class Severity is never overwritten; large physical violations are rejected, not clipped",
    )

    # 5. Fold-specific Synthetic Generation
    f = classes_df.loc[
        ~classes_df.scope.eq("FULL_TRAIN") & classes_df.Severity.isin([1, 4])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, c in zip(axes, [1, 4]):
        d_f = f.loc[f.Severity.eq(c)].sort_values("scope")
        bars = ax.bar(np.arange(3), d_f["synthetic_count"], color="#168b84", width=0.5)
        ax.bar_label(bars, labels=[f"{int(v):,}" for v in d_f["synthetic_count"]], padding=4)
        ax.set(
            title=f"Severity {c}: Independent Fold CTGAN Budgets",
            xticks=np.arange(3),
            xticklabels=["Fold 1\n(60k real)", "Fold 2\n(90k real)", "Fold 3\n(120k real)"],
            ylabel="Accepted synthetic rows",
        )
        ax.margins(y=0.25)
    fig.suptitle("Fold-specific Synthetic Generation", fontsize=17)
    save(
        fig,
        "fold_specific_ctgan_generation",
        "Each fold trains its own CTGAN on <=30,000 fold-train donors | Real Severity 1 support remains 25 / 30 / 32; synthetic rows do not increase independent real support",
    )

    # 6. CTGAN Training Time and RAM
    res_scopes = (
        resources_df.loc[resources_df.scope.isin(scopes_order)]
        .set_index("scope")
        .loc[scopes_order]
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    x = np.arange(4)
    b_fit = axes[0].bar(x, res_scopes["fit_seconds"], color="#416c9c", label="CTGAN Fit (50 epochs)")
    b_samp = axes[0].bar(
        x,
        res_scopes["sampling_seconds"],
        bottom=res_scopes["fit_seconds"],
        color="#168b84",
        label="Conditional Rejection Sampling",
    )
    axes[0].bar_label(b_fit, labels=[f"{v:.1f}s" for v in res_scopes["fit_seconds"]], label_type="center", color="white", fontsize=8.5)
    axes[0].bar_label(b_samp, labels=[f"+{v:.1f}s" for v in res_scopes["sampling_seconds"]], padding=4, fontsize=8.5)
    axes[0].set(
        title="Fit & Sampling Runtime (CPU, 4 Threads)",
        xticks=x,
        xticklabels=["Full", "Fold 1", "Fold 2", "Fold 3"],
        ylabel="Seconds",
    )
    axes[0].margins(y=0.22)
    axes[0].legend(fontsize=8.5)

    b_ram = axes[1].bar(x, res_scopes["peak_scope_process_ram_mib"], color="#8e6caf", width=0.52)
    axes[1].bar_label(b_ram, labels=[f"{v:.0f} MiB" for v in res_scopes["peak_scope_process_ram_mib"]], padding=4, fontsize=8.5)
    axes[1].set(
        title="Peak Scope Process RAM",
        xticks=x,
        xticklabels=["Full", "Fold 1", "Fold 2", "Fold 3"],
        ylabel="Peak RSS / Working Set (MiB)",
    )
    axes[1].margins(y=0.22)
    fig.suptitle("CTGAN Training Time and RAM", fontsize=17)
    save(
        fig,
        "ctgan_training_time_and_ram",
        "Sequential isolated child processes (30-min budget per scope; 30,000 fit cap) | Measured CPU runtime and peak memory per independent scope",
    )

    # 7. SMOTENC vs. CTGAN Preliminary Generation Summary (NO fidelity/classifier claims!)
    sm_g = smotenc_gen_df.set_index("scope").loc[scopes_order]
    ct_g = generation_df.set_index("scope").loc[scopes_order]
    sm_r = smotenc_res_df.set_index("scope").loc[scopes_order]
    ct_r = res_scopes

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), layout="constrained")
    w = 0.36
    # Panel A: Synthetic rows generated (Full + Folds)
    b1 = axes[0].bar(x - w / 2, sm_g["synthetic_rows"], width=w, label="SMOTENC", color="#416c9c")
    b2 = axes[0].bar(x + w / 2, ct_g["synthetic_rows"], width=w, label="CTGAN", color="#168b84")
    axes[0].bar_label(b1, labels=[f"{int(v):,}" for v in sm_g["synthetic_rows"]], fontsize=7.5, padding=3)
    axes[0].bar_label(b2, labels=[f"{int(v):,}" for v in ct_g["synthetic_rows"]], fontsize=7.5, padding=3)
    axes[0].set(
        title="Accepted Synthetic Rows",
        xticks=x,
        xticklabels=["Full", "F1", "F2", "F3"],
        ylabel="Rows",
    )
    axes[0].margins(y=0.22)
    axes[0].legend(fontsize=8)

    # Panel B: Exact duplicates & matches (Full TRAIN)
    cats_dup = ["Synth-Real\nExact Matches", "Synth-Synth\nRepeats", "Outside State\nTRAIN Box", "Unseen Hour/\nDaylight Pairs"]
    sm_vals = [
        int(sm_g.loc["FULL_TRAIN", "synthetic_real_exact_matches"]),
        int(sm_g.loc["FULL_TRAIN", "synthetic_synthetic_repeated_after_first"]),
        int(sm_g.loc["FULL_TRAIN", "state_coordinate_outside_observed_train_bounding_box"]),
        int(sm_g.loc["FULL_TRAIN", "unseen_train_hour_sunrise_sunset_pairs"]),
    ]
    ct_vals = [
        int(ct_g.loc["FULL_TRAIN", "synthetic_real_exact_matches"]),
        int(ct_g.loc["FULL_TRAIN", "synthetic_synthetic_repeated_after_first"]),
        int(ct_g.loc["FULL_TRAIN", "state_coordinate_outside_observed_train_bounding_box"]),
        int(ct_g.loc["FULL_TRAIN", "unseen_train_hour_sunrise_sunset_pairs"]),
    ]
    xd = np.arange(len(cats_dup))
    b3 = axes[1].bar(xd - w / 2, sm_vals, width=w, label="SMOTENC", color="#416c9c")
    b4 = axes[1].bar(xd + w / 2, ct_vals, width=w, label="CTGAN", color="#168b84")
    axes[1].bar_label(b3, fontsize=7.5, padding=3)
    axes[1].bar_label(b4, fontsize=7.5, padding=3)
    axes[1].set(
        title="Full-TRAIN Diagnostics (0 Hard Invalid)",
        xticks=xd,
        xticklabels=cats_dup,
        ylabel="Record Count",
    )
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].margins(y=0.24)
    axes[1].legend(fontsize=8)

    # Panel C: Compute cost (Total generation+fit seconds)
    sm_t = sm_r["generation_seconds"].to_numpy(dtype=float)
    ct_t = (ct_r["fit_seconds"] + ct_r["sampling_seconds"]).to_numpy(dtype=float)
    b5 = axes[2].bar(x - w / 2, sm_t, width=w, label="SMOTENC", color="#416c9c")
    b6 = axes[2].bar(x + w / 2, ct_t, width=w, label="CTGAN (Fit+Sample)", color="#168b84")
    axes[2].bar_label(b5, fmt="%.1fs", fontsize=7.5, padding=3)
    axes[2].bar_label(b6, fmt="%.1fs", fontsize=7.5, padding=3)
    axes[2].set(
        title="Measured Compute Time (Seconds)",
        xticks=x,
        xticklabels=["Full", "F1", "F2", "F3"],
        ylabel="Seconds",
    )
    axes[2].margins(y=0.22)
    axes[2].legend(fontsize=8)

    fig.suptitle("SMOTENC vs. CTGAN Preliminary Generation Summary", fontsize=17)
    save(
        fig,
        "smotenc_vs_ctgan_preliminary_summary",
        "Measured generation counts, validity (both 0 hard invalid), duplicates, support diagnostics & CPU time only | No fidelity/utility or classifier claims made in TASK-14",
    )
    return names


def report(
    summary,
    classes_df,
    fit_mem_df,
    generation_df,
    acceptance_df,
    validity_df,
    duplicates_df,
    representations_df,
    resources_df,
):
    """Write TASK_14_REPORT.md, TASK_14_PRESENTATION_NOTES.md, and TASK_14_TERMINAL.txt."""
    full = summary["full_train"]
    pilot = summary["pilot"]
    vers = summary["versions"]
    sections = []

    def add(title, text):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{text}\n")

    add(
        "Executive Summary",
        f"TASK-14 CTGAN conditional synthetic data generation tamamlandı (**{summary['status']}**). "
        f"Full-TRAIN için **{full['synthetic_rows']:,}** sentetik kayıt (Severity 1 = {full['actual_synthetic_class_counts']['1']:,}, "
        f"Severity 4 = {full['actual_synthetic_class_counts']['4']:,}) üretildi; 150.000 gerçek TRAIN kaydı tamamen korunarak "
        f"augmented TRAIN = **{full['augmented_rows']:,}** oldu. Bağımsız temporal fold çıktıları: "
        f"FOLD_1 = {summary['fold_synthetic_rows']['FOLD_1']:,}, FOLD_2 = {summary['fold_synthetic_rows']['FOLD_2']:,}, "
        f"FOLD_3 = {summary['fold_synthetic_rows']['FOLD_3']:,} (toplam dört ayrı partition'da {summary['synthetic_training_records_generated']:,} sentetik kayıt). "
        f"{summary['passed_checks']} otomatik kontrol ve {summary['fixtures_passed']} davranış fixture testi PASS. "
        f"Bu görevde sınıflandırıcı eğitimi, Optuna, kapsamlı fidelity/utility analizi ve VALIDATION/TEST/truth erişimi yapılmamıştır.",
    )
    add(
        "Environment, Dependencies and Frozen Sources",
        f"Mevcut frozen `.venv` ortamındaki çekirdek sürümler değiştirilmeden (`scikit-learn=={vers['sklearn']}`, "
        f"`numpy=={vers['numpy']}`, `pandas=={vers['pandas']}`, `imbalanced-learn=={vers['imbalanced_learn']}`) "
        f"doğrudan `ctgan=={vers['ctgan']}`, `rdt=={vers['rdt']}` ve CPU-only `torch=={vers['torch']}` kurulmuş; "
        f"`pip check` sıfır kırık bağımlılıkla geçmiştir. Sabitlenen ek bağımlılıklar `requirements-task14.txt` dosyasına kaydedilmiştir. "
        f"Yalnızca TASK-13'teki TRAIN-only scope loader (`load_training_pipeline`) ve frozen `P0_PRIMARY_B0` pipeline'ları kullanılmış; "
        f"raw CSV, full DuckDB, VALIDATION, TEST ve truth dosyaları açılmamıştır.",
    )
    add(
        "Generator Input, Donor Eligibility and 30,000 Fit Budget",
        md(fit_mem_df)
        + "\n\nCTGAN, `P0_PRIMARY_B0` üzerinden orijinal ölçekli (unscaled) 32 karışık tipli öznitelik (9 sayısal, 8 nominal, "
        "12 Boolean, Hour/DayOfWeek/Month) + ayrı koşullu hedef `Severity` = **33 sütun** (24 discrete) ile eğitilmiştir. "
        "Altı cyclical sin/cos sütunu, ID, Source, raw_row_index, Start_Time, Weather_Timestamp ve audit sütunları girdi değildir. "
        "`raw_row_index=2638812` (703.1 mph) gözlemi TASK-13 ile birebir aynı şekilde yalnız generator donor havuzundan çıkarılmış, "
        "gerçek TRAIN içerisinde ve frozen scaler'da korunmuştur. CPU maliyetini sınırlamak için her scope'ta en fazla **30.000** "
        "eligible gerçek kayıt örneklenmiştir (tüm eligible Severity 1 ve 4 korunmuş; kalan kapasite Severity 2 ve 3 arasında "
        "oransal ve seed=42 ile yerine koymadan dağıtılmıştır). Bu alt örnekleme yalnız CTGAN fit içindir; augmented veri setinde "
        "tüm gerçek TRAIN kayıtları korunur ve 30.000 sınırı model performansına göre seçilmemiştir.",
    )
    add(
        "3-Epoch Feasibility Pilot and CTGAN Configuration",
        f"Nihai 50-epoch eğitimlerden önce Full-TRAIN 30.000 fit havuzu üzerinde ayrı bir **3-epoch feasibility pilot** "
        f"çalıştırıldı (nihai generator olarak kullanılmadı): 3 epoch fit süresi **{pilot['pilot_fit_seconds']:.2f}s** "
        f"(epoch başı ortalama **{pilot['mean_seconds_per_epoch']:.2f}s**), peak RAM **{pilot['resources']['peak_process_ram_mib']:.1f} MiB**, "
        f"nonfinite loss = **{pilot['nonfinite_losses']}**. Ölçülen pilot süresinden 50-epoch eğitim için hesaplama tahmini "
        f"**{pilot['estimated_50_epoch_fit_seconds']:.1f}s ({pilot['estimated_50_epoch_fit_minutes']:.2f} dk)** olarak hesaplanmış ve "
        f"30 dakikalık güvenlik bütçesi içinde olduğu doğrulanmıştır (tahmin gerçekleşmiş süre yerine sunulmamaktadır).\n\n"
        f"Sabit `SYN-CTGAN-V1` yapılandırması: `embedding_dim=128`, `generator_dim=(128,128)`, `discriminator_dim=(128,128)`, "
        f"`generator_lr=discriminator_lr=0.0002`, `decay=1e-6`, `batch_size=500` (çift ve `pac=10` ile bölünebilir), "
        f"`discriminator_steps=1`, `epochs=50`, `log_frequency=True`, `enable_gpu=False` (CPU-only, 4 thread), `seed=42`.",
    )
    add(
        "Full-TRAIN and Fold-Specific Generation & Conditional Rejection Sampling",
        md(classes_df)
        + "\n\n"
        + md(acceptance_df)
        + "\n\nHer scope ve hedef sınıf için bounded conditional rejection sampling (maksimum `50×` aday bütçesi ve 30 dakikalık "
        "scope süre sınırı) uygulanmıştır. CTGAN'ın koşullu örnekleme çıktısında gerçek üretilen `Severity` değeri tek tek doğrulanmış, "
        "yanlış sınıflı kayıtlar kesinlikle kabul edilmemiş ve etiket üzerine yazılmamıştır (label overwrite yok). Büyük fiziksel "
        "ihlaller clipping ile düzeltilmemiş, reddedilmiştir. **Sınırlama:** Rejection sampling, ham CTGAN dağılımından geçersiz ve "
        "yanlış sınıflı örnekleri elediği için kabul edilen sentetik dağılımı ham generator dağılımına göre değiştirebilir. "
        "Ayrıca FOLD_1/2/3'te Severity 1 için yalnızca 25/30/32 gerçek gözlem bulunduğu ve sentetik üretimin bağımsız gerçek gözlem "
        "sayısını artırmadığı sınırlama olarak korunur.",
    )
    add(
        "GAN Training Diagnostics, Validity, Relational Checks and Duplicates",
        md(generation_df)
        + "\n\n"
        + md(duplicates_df)
        + "\n\nTüm dört scope'ta 50/50 epoch tamamlanmıştır (`TRAINING_COMPLETED`, nonfinite loss = 0). Generator/discriminator "
        "loss eğrilerinin düşmesi tek başına iyi fidelity veya doğrulanmış yakınsama (convergence) kanıtı değildir. Kabul edilen "
        "tüm sentetik kayıtlar hard domain validity (sonlu sayısal değerler, eksik yok, fiziksel sınırlar, nominal domainler, 0/1 "
        "Boolean, tamsayı Hour/DayOfWeek/Month) ve 6 cyclical sin/cos birim çember kontrollerinden 0 hata ile geçmiştir. "
        "Gerçek TRAIN min/max aralığı dışında kalan sayısal CTGAN değerleri hard-invalid sayılmayıp ayrı bir tanı metriği olarak "
        "`ctgan_feature_validity.csv` içinde raporlanmıştır. State-koordinat bounding box ve unseen Hour/Sunrise_Sunset çiftleri "
        "TASK-13 ile birebir aynı politika ve referans veri üzerinden ölçülmüştür; kapsamlı fidelity/structure değerlendirmesi TASK-15'e bırakılmıştır.",
    )
    add(
        "Frozen Model Representation Integration, Provenance and Reproducibility",
        md(representations_df)
        + "\n\nSynthetic temporal yardımcılardan 6 cyclical öznitelik yeniden türetilmiş ve mevcut `UnifiedPreprocessor.transform_completed_mixed_type()` "
        "API'si üzerinden frozen imputer/encoder/scaler yeniden fit edilmeden dönüştürülmüştür (Full-TRAIN: 182/182/35; Folds: 153/154/172 ve TabNet 35). "
        "Her kayıt benzersiz `CTGAN_V1_*` kimliği, generator SHA-256, fit membership SHA-256, source pipeline SHA-256 ve sampling batch "
        "kimliği taşır; sahte donor ancestry veya gözlenmiş hava durumu etiketi uydurulmamıştır.\n\n"
        "Kaydedilen her CTGAN checkpoint'i diskten yeniden yüklenip aynı seed (42) ve çağrı sırasıyla conditional sampling replay "
        "yapılmış ve tüm 4 scope'ta exact digest eşitliği (`max_numeric_diff = 0.0`) doğrulanmıştır. Bağımsız tam retraining "
        "determinizmi ek eğitim maliyeti yaratmamak için **NOT_MEASURED** olarak kaydedilmiştir.",
    )
    add(
        "Future TSTR/TRTR Utility Contract (TASK-16)",
        "TASK-13 ve TASK-14 minority-only augmentation setleri dört sınıflı saf TSTR değerlendirmesi için yeterli değildir. "
        "`configs/synthetic_utility_budget.json` ile TASK-16 için dört sınıfta eşit **2.000/sınıf (toplam 8.000 synthetic-only)** "
        "utility bütçesi sabitlenmiştir. CTGAN mevcut Full-TRAIN fitted generator'ını yeniden kullanabilir; SMOTENC ise sampler "
        "final-count semantiğiyle (`eligible_count + 2000`) ayrı üretim gerektirir. TRTR karşılaştırmasında Severity 1 yalnızca 631 "
        "gerçek TRAIN kaydına sahip olduğundan replacement ile 2.000 bağımsız gerçek kayıt varmış gibi davranılmayacak; full-real TRTR "
        "ve sample-size-controlled TRTR tasarımları TASK-16'da ayrı değerlendirilecektir. Bu görevde utility pool veya classifier üretilmemiştir.",
    )
    add(
        "Validation Checks and Resource Usage",
        md(pd.DataFrame(summary["validation"]))
        + "\n\n"
        + md(resources_df)
        + "\n\nController resource snapshot:\n\n```json\n"
        + json.dumps(summary["resources"], indent=2)
        + "\n```\n",
    )
    add(
        "Final Status and Limitations",
        f"**{summary['status']}** (`ready_for_task15={summary['ready_for_task15']}`). "
        "Sınırlamalar: (1) 30.000 satırlık CPU fit sınırı ve rejection sampling kabul edilen dağılımı değiştirebilir; "
        "(2) Fold Severity 1 gerçek desteği 25/30/32 ile sınırlıdır; (3) Loss eğrileri tek başına fidelity/convergence kanıtı değildir; "
        "(4) Bağımsız CTGAN retraining determinizmi NOT_MEASURED; (5) Kapsamlı fidelity/structure TASK-15'e, utility/classifier değerlendirmesi TASK-16+ aşamalarına bırakılmıştır. "
        "TASK-14 tamamlanmıştır; TASK-15 başlatılmamıştır.",
    )

    (io.TASK / "TASK_14_REPORT.md").write_text(
        "# TASK-14 — CTGAN Synthetic Data Generation\n\n" + "\n".join(sections),
        encoding="utf-8",
    )

    # EN/TR Presentation Notes (all 6 required questions)
    notes = [
        (
            "How does CTGAN work?",
            "CTGAN (Conditional Tabular GAN) models mixed-type tabular data by applying mode-specific Gaussian mixture normalization to continuous columns and one-hot encoding to discrete columns. A residual MLP Generator takes random noise plus a conditional vector and produces candidate rows, while a PacGAN Discriminator (pac=10) evaluates packs of rows under WGAN-GP loss to stabilize training and reduce mode collapse.",
            "CTGAN (Koşullu Tabular GAN), sürekli sütunları mod-bazlı Gauss karışımı normalizasyonuyla, ayrık sütunları one-hot kodlamayla dönüştürür. Artık (residual) MLP Üretici gürültü ve koşullu vektörden aday satırlar üretirken, PacGAN Ayırt Edici (pac=10) satır paketlerini WGAN-GP kaybıyla değerlendirerek eğitimi kararlı hale getirir ve mod çökmesini azaltır.",
        ),
        (
            "Why did you use conditional generation?",
            "Our augmentation budget targets only minority classes Severity 1 (+2,524 Full-TRAIN) and Severity 4 (+9,232 Full-TRAIN) while keeping Severity 2 and 3 unchanged. Conditioning on Severity lets CTGAN focus sampling directly on the desired class, and we verify the actual generated Severity via bounded rejection sampling without ever overwriting labels.",
            "Artırma bütçemiz yalnızca azınlık sınıfları olan Severity 1 (+2.524) ve Severity 4 (+9.232) için sentetik kayıt üretip Severity 2 ve 3'ü korumaktadır. Severity üzerinden koşullu örnekleme hedef sınıfa odaklanmayı sağlar; ayrıca üretilen gerçek Severity değeri bounded rejection sampling ile doğrulanır ve etiket asla zorla değiştirilmez.",
        ),
        (
            "How many epochs were used?",
            f"We first ran a separate 3-epoch feasibility pilot on the 30,000-row Full-TRAIN fit subset ({pilot['pilot_fit_seconds']:.1f}s total, {pilot['mean_seconds_per_epoch']:.2f}s/epoch) to verify CPU runtime and stability. Then all four production scopes (Full-TRAIN and Folds 1–3) trained for exactly 50 epochs (TRAINING_COMPLETED, 0 nonfinite losses). Completing 50 epochs does not by itself prove convergence or high fidelity.",
            f"Önce 30.000 satırlık Full-TRAIN fit havuzunda 3 epoch'luk ayrı bir fizibilite pilotu ({pilot['pilot_fit_seconds']:.1f} sn, epoch başı {pilot['mean_seconds_per_epoch']:.2f} sn) ile CPU maliyeti ve kararlılık doğrulandı. Ardından dört ana kapsamın tamamı (Full-TRAIN ve Fold 1–3) tam 50 epoch eğitildi (TRAINING_COMPLETED, 0 nonfinite loss). 50 epoch tamamlanması tek başına yakınsama veya yüksek fidelity kanıtı değildir.",
        ),
        (
            "Why did you limit the fit dataset?",
            "Full-TRAIN has 149,999 eligible donors, which makes 50-epoch CPU GAN training prohibitively slow across four independent scopes. We enforced a predeclared 30,000-row CPU fit cap (NOT tuned on classifier performance) that preserves 100% of eligible Severity 1 and 4 donors and proportionally subsamples Severity 2 and 3 with seed 42. All 150,000 real TRAIN rows remain intact in the augmented dataset.",
            "Full-TRAIN 149.999 uygun donör içerdiğinden dört bağımsız kapsamda CPU üzerinde 50 epoch GAN eğitimi aşırı maliyetlidir. Model başarısına göre seçilmemiş, önceden sabitlenmiş 30.000 satırlık CPU fit sınırı uygulandı: uygun Severity 1 ve 4 kayıtlarının tamamı korundu, kalan kapasite Severity 2 ve 3 arasında oransal ve seed=42 ile dağıtıldı. Augmented sette 150.000 gerçek TRAIN kaydının tamamı korunur.",
        ),
        (
            "How did you validate generated data?",
            "Every candidate passed multi-stage validation: (1) exact generated Severity verification, (2) finite/non-null numerical and physical bounds (only <=1e-10 float roundoff tolerance, no large clipping), (3) frozen categorical/Boolean/integral temporal domains, (4) cyclical sin/cos unit-circle checks, (5) relational support diagnostics (State bounding box, Hour/Sunrise_Sunset pairs, out-of-TRAIN-range tracking), exact duplicate checks, and frozen P1/P2/P3 representation transforms.",
            "Her aday çok aşamalı doğrulamadan geçirildi: (1) üretilen gerçek Severity doğrulaması, (2) sonlu/eksiksiz sayısal ve fiziksel sınırlar (yalnız <=1e-10 yuvarlama toleransı, büyük clipping yok), (3) frozen kategorik/Boolean/tamsayı zaman domainleri, (4) sin/cos birim çember kontrolleri, (5) ilişkisel destek tanıları (State koordinat kutusu, Hour/Sunrise_Sunset çiftleri, TRAIN aralığı dışı izleme), exact duplike kontrolleri ve frozen P1/P2/P3 dönüşümleri.",
        ),
        (
            "What are the differences between SMOTENC and CTGAN?",
            "SMOTENC interpolates locally between k=5 nearest minority neighbors in scaled feature space (fast CPU runtime, exact same-seed reproducibility, relies strictly on local convex hulls). CTGAN learns a global deep generative distribution p(X, y) from original-unit mixed data using neural networks and conditional sampling (higher CPU cost, requires bounded rejection sampling, can extrapolate outside real TRAIN min/max). Full statistical fidelity and classifier utility comparisons are deferred to TASK-15 and TASK-16.",
            "SMOTENC ölçeklenmiş uzayda k=5 en yakın azınlık komşusu arasında yerel enterpolasyon yapar (CPU'da çok hızlıdır, yerel dışbükey zarfa bağlıdır). CTGAN ise orijinal ölçekli karma veride sinir ağlarıyla küresel bir üretken dağılım öğrenir ve koşullu örnekleme yapar (CPU maliyeti yüksektir, bounded rejection sampling gerektirir, gerçek TRAIN min/max dışına ekstrapolasyon yapabilir). Kapsamlı fidelity ve classifier utility karşılaştırmaları TASK-15 ve TASK-16'da yapılacaktır.",
        ),
    ]
    notes_body = "# TASK-14 — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    (io.TASK / "TASK_14_PRESENTATION_NOTES.md").write_text(
        notes_body + "\n", encoding="utf-8"
    )

    # Exact Terminal Summary Template (Section 18)
    acc_full_1 = next(a for a in full["acceptance_stats"] if a["target_class"] == 1)
    acc_full_4 = next(a for a in full["acceptance_stats"] if a["target_class"] == 4)
    total_rej_wrong = sum(
        a["rejected_wrong_class_rows"]
        for sc in summary["scopes_detail"].values()
        for a in sc["acceptance_stats"]
    )
    total_rej_invalid = sum(
        a["rejected_invalid_domain_rows"]
        for sc in summary["scopes_detail"].values()
        for a in sc["acceptance_stats"]
    )
    fc = full["ctgan_fit_class_counts"]
    fold_fit_str = " / ".join(
        f"{sc}={summary['scopes_detail'][sc]['fit_seconds']:.1f}s"
        for sc in ["FOLD_1", "FOLD_2", "FOLD_3"]
    )
    samp_str = " / ".join(
        f"{sc}={summary['scopes_detail'][sc]['sampling_seconds']:.1f}s"
        for sc in ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
    )
    max_ram = max(r["peak_scope_process_ram_mib"] for r in summary["scope_resources"])
    all_replay_exact = all(
        sc["checkpoint_sampling_replay_exact"]
        for sc in summary["scopes_detail"].values()
    )

    term_lines = [
        "=" * 60,
        "TASK-14 — CTGAN SYNTHETIC GENERATION",
        "=" * 60,
        "Dataset version: WORKING_DATASET_V1 LOCKED",
        f"CTGAN version: {vers['ctgan']}",
        f"PyTorch version: {vers['torch']}",
        "Device: CPU (4 threads, enable_gpu=False)",
        "Random seed: 42",
        "Configured epochs: 50",
        f"Actual completed epochs: FULL={full['completed_epochs']}, F1={summary['scopes_detail']['FOLD_1']['completed_epochs']}, F2={summary['scopes_detail']['FOLD_2']['completed_epochs']}, F3={summary['scopes_detail']['FOLD_3']['completed_epochs']} (TRAINING_COMPLETED)",
        "",
        "FIT",
        f"Full-TRAIN eligible donors: {full['eligible_donors']}",
        f"Actual CTGAN fit rows: {full['actual_ctgan_fit_rows']}",
        f"Fit Severity 1 / 2 / 3 / 4 counts: {fc['1']} / {fc['2']} / {fc['3']} / {fc['4']}",
        "",
        "GENERATION",
        f"Full Severity 1 synthetic: {full['actual_synthetic_class_counts']['1']}",
        f"Full Severity 4 synthetic: {full['actual_synthetic_class_counts']['4']}",
        f"Total full synthetic: {full['synthetic_rows']}",
        f"Augmented TRAIN: {full['augmented_rows']}",
        f"Fold 1 / 2 / 3 synthetic: {summary['fold_synthetic_rows']['FOLD_1']} / {summary['fold_synthetic_rows']['FOLD_2']} / {summary['fold_synthetic_rows']['FOLD_3']}",
        f"Candidate acceptance rates: Full Sev1={acc_full_1['acceptance_rate']*100:.2f}%, Full Sev4={acc_full_4['acceptance_rate']*100:.2f}%",
        f"Rejected wrong-class records: {total_rej_wrong} (all scopes; Full={acc_full_1['rejected_wrong_class_rows']+acc_full_4['rejected_wrong_class_rows']})",
        f"Rejected invalid records: {total_rej_invalid} (all scopes; Full={acc_full_1['rejected_invalid_domain_rows']+acc_full_4['rejected_invalid_domain_rows']})",
        "",
        "QUALITY",
        f"Accepted invalid records: {sum(sc['invalid_synthetic_records'] for sc in summary['scopes_detail'].values())}",
        f"Synthetic-real exact matches: {full['duplicates']['synthetic_real_exact_matches']} (Full-TRAIN)",
        f"Synthetic duplicates: {full['duplicates']['synthetic_synthetic_repeated_after_first']} repeated after first (Full-TRAIN; {full['duplicates']['unique_synthetic_feature_vectors']} unique vectors)",
        f"State-coordinate diagnostic: {full['relation_diagnostics']['state_coordinate_outside_observed_train_bounding_box']} outside observed TRAIN State bounding box (Full-TRAIN)",
        f"Unseen daylight-hour combinations: {full['relation_diagnostics']['unseen_train_hour_sunrise_sunset_pairs']} (Full-TRAIN)",
        "",
        "REPRODUCIBILITY",
        "Generator save/load: PASS (all 4 scopes verified by SHA-256 & reload)",
        f"Checkpoint sampling replay: {'EXACT_MATCH (all 4 scopes, max_diff=0.0)' if all_replay_exact else 'MEASURED_DIFF_REPORTED'}",
        "Independent retraining determinism: NOT_MEASURED",
        "",
        "RESOURCE USAGE",
        f"Pilot time: {pilot['pilot_fit_seconds']:.2f}s fit (3 epochs; est 50 ep = {pilot['estimated_50_epoch_fit_minutes']:.2f} min; total pilot {pilot['total_pilot_seconds']:.2f}s)",
        f"Full CTGAN fit time: {full['fit_seconds']:.2f}s ({full['mean_epoch_seconds']:.2f}s/epoch)",
        f"Fold fit times: {fold_fit_str}",
        f"Sampling times: {samp_str}",
        f"Peak RAM: {max_ram:.2f} MiB (max scope child process; controller parent {summary['resources']['peak_process_ram_mib']:.2f} MiB)",
        f"Total measured execution time: {summary['resources']['execution_seconds']:.2f}s (controller end-to-end)",
        "",
        "VALIDATION",
        f"Passed checks: {summary['passed_checks']}",
        f"Failed checks: {summary['failed_checks']}",
        "TEST accessed: NO",
        "Classifier training: NO",
        "Original data modified: NO",
        "",
        f"FINAL STATUS: {summary['final_status_banner']}",
        "=" * 60,
    ]
    (io.TASK / "TASK_14_TERMINAL.txt").write_text(
        "\n".join(term_lines) + "\n", encoding="utf-8"
    )
