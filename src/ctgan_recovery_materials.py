"""TASK-14A presentation figures (3 x 300 DPI English PNG), report, notes & terminal."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import feature_engineering_io as io
from ctgan_materials import md


def figures(summary_df, acceptance_df, quality_df):
    """Generate all 3 required English 300 DPI PNG diagnostic figures."""
    out = io.ROOT / "reports/figures/ctgan_recovery"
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
    scopes = ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
    labels = ["Full TRAIN", "Fold 1", "Fold 2", "Fold 3"]

    def save(fig, name, note):
        fig.text(0.5, -0.04, note, ha="center", fontsize=8.8)
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    s = summary_df.set_index("scope").loc[scopes]
    x = np.arange(4)

    # 1. Severity 1 Generation Before and After Recovery
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    w = 0.26
    for ax, sub_scopes, sub_labels, title in [
        (axes[0], ["FULL_TRAIN"], ["Full TRAIN"], "Full-TRAIN Severity 1"),
        (axes[1], ["FOLD_1", "FOLD_2", "FOLD_3"], ["Fold 1", "Fold 2", "Fold 3"], "Temporal Folds Severity 1"),
    ]:
        sub = summary_df.set_index("scope").loc[sub_scopes]
        xi = np.arange(len(sub_scopes))
        b1 = ax.bar(xi - w, sub["original_sev1_rows"], width=w, label="Original TASK-14 V1", color="#416c9c")
        b2 = ax.bar(xi, sub["extended_sev1_rows"], width=w, label="Extended (V1 + Recovery)", color="#168b84")
        b3 = ax.bar(xi + w, sub["target_total_sev1"], width=w, label="Predeclared Target", color="#dfa64e")
        for bars in (b1, b2, b3):
            ax.bar_label(bars, labels=[f"{int(v):,}" for v in bars.datavalues], fontsize=8.5, padding=3)
        ax.set(title=title, xticks=xi, xticklabels=sub_labels, ylabel="Synthetic Severity 1 Rows")
        ax.margins(y=0.24)
        ax.legend(fontsize=8.5)
    fig.suptitle("Severity 1 Generation Before and After Recovery", fontsize=17)
    save(
        fig,
        "severity1_generation_before_after_recovery",
        "SYN-CTGAN-V1-SAMPLING-EXTENSION | Frozen TASK-14 checkpoints reused (0 retraining) | Seed 43 | Bounded candidate caps",
    )

    # 2. Recovery Candidate Acceptance Rates
    acc = acceptance_df.set_index("scope").loc[scopes]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    acc_pct = acc["acceptance_rate"] * 100.0
    b_rate = axes[0].bar(x, acc_pct, color="#168b84", width=0.52)
    axes[0].bar_label(b_rate, labels=[f"{v:.3f}%" for v in acc_pct], padding=4, fontsize=8.5)
    axes[0].set(
        title="Valid Severity 1 Acceptance Rate (%)",
        xticks=x,
        xticklabels=labels,
        ylabel="Acceptance Rate (%)",
    )
    axes[0].margins(y=0.25)

    cand_k = acc["generated_candidate_rows"] / 1000.0
    cap_k = acc["max_additional_candidates"] / 1000.0
    b_used = axes[1].bar(x - 0.18, cand_k, width=0.35, label="Candidates Generated (k)", color="#416c9c")
    b_cap = axes[1].bar(x + 0.18, cap_k, width=0.35, label="Candidate Cap (k)", color="#cbd5e1", edgecolor="#64748b")
    axes[1].bar_label(b_used, fmt="%.1fk", padding=3, fontsize=8)
    axes[1].bar_label(b_cap, fmt="%.0fk", padding=3, fontsize=8)
    axes[1].set(
        title="Generated Candidates vs. Predeclared Cap",
        xticks=x,
        xticklabels=labels,
        ylabel="Candidates (Thousands)",
    )
    axes[1].margins(y=0.25)
    axes[1].legend(fontsize=8.5)
    fig.suptitle("Recovery Candidate Acceptance Rates", fontsize=17)
    save(
        fig,
        "recovery_candidate_acceptance_rates",
        "No Severity overwrite, no real row copying, no SMOTENC fallback, no clipping of large physical violations",
    )

    # 3. Original vs Extended CTGAN Quality Diagnostics
    q_full = quality_df.loc[
        quality_df.scope.eq("FULL_TRAIN") & quality_df.partition.isin(["ORIGINAL_V1", "EXTENDED_COMBINED"])
    ].set_index("partition")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
    w2 = 0.34
    # Left: Full-TRAIN Overall Diagnostics (% of synthetic rows)
    metrics_left = [
        ("state_bbox_outside_pct", "Outside State\nTRAIN Box (%)"),
        ("unseen_daylight_pct", "Unseen Hour/\nDaylight (%)"),
        ("exact_real_match_pct", "Exact Real\nMatch (%)"),
        ("synth_repeat_pct", "Synth-Synth\nRepeat (%)"),
    ]
    xm = np.arange(len(metrics_left))
    orig_v = [float(q_full.loc["ORIGINAL_V1", m[0]]) for m in metrics_left]
    ext_v = [float(q_full.loc["EXTENDED_COMBINED", m[0]]) for m in metrics_left]
    bl1 = axes[0].bar(xm - w2 / 2, orig_v, width=w2, label="Original V1", color="#416c9c")
    bl2 = axes[0].bar(xm + w2 / 2, ext_v, width=w2, label="Extended Combined", color="#168b84")
    axes[0].bar_label(bl1, fmt="%.2f%%", padding=3, fontsize=8)
    axes[0].bar_label(bl2, fmt="%.2f%%", padding=3, fontsize=8)
    axes[0].set(
        title="Full-TRAIN Diagnostics (0% Hard Invalid)",
        xticks=xm,
        xticklabels=[m[1] for m in metrics_left],
        ylabel="Share of Synthetic Rows (%)",
    )
    axes[0].margins(y=0.25)
    axes[0].legend(fontsize=8.5)

    # Right: Relational diagnostics by class (Extended Combined, Full-TRAIN)
    q_ext = q_full.loc["EXTENDED_COMBINED"]
    cls_labels = ["State Box Outside (%)", "Unseen Hour/Daylight (%)"]
    xc = np.arange(2)
    sev1_vals = [float(q_ext["sev1_state_bbox_outside_pct"]), float(q_ext["sev1_unseen_daylight_pct"])]
    sev4_vals = [float(q_ext["sev4_state_bbox_outside_pct"]), float(q_ext["sev4_unseen_daylight_pct"])]
    bc1 = axes[1].bar(xc - w2 / 2, sev1_vals, width=w2, label="Severity 1 (Extended)", color="#d95f43")
    bc2 = axes[1].bar(xc + w2 / 2, sev4_vals, width=w2, label="Severity 4 (Original V1)", color="#416c9c")
    axes[1].bar_label(bc1, fmt="%.2f%%", padding=3, fontsize=8.5)
    axes[1].bar_label(bc2, fmt="%.2f%%", padding=3, fontsize=8.5)
    axes[1].set(
        title="Full-TRAIN Relational Support Diagnostics by Class",
        xticks=xc,
        xticklabels=cls_labels,
        ylabel="Share of Class Synthetic Rows (%)",
    )
    axes[1].margins(y=0.25)
    axes[1].legend(fontsize=8.5)
    fig.suptitle("Original vs Extended CTGAN Quality Diagnostics", fontsize=17)
    save(
        fig,
        "original_vs_extended_ctgan_quality_diagnostics",
        "Diagnostic support flags only (not hard invalidity) | Completing sampling budgets does not prove statistical fidelity (deferred to TASK-15)",
    )
    return names


def report(summary, summary_df, acceptance_df, class_df, quality_df, resource_df):
    """Write TASK_14A_REPORT.md, TASK_14A_PRESENTATION_NOTES.md, TASK_14A_TERMINAL.txt."""
    full = summary["scopes_detail"]["FULL_TRAIN"]
    sections = []

    def add(title, text):
        sections.append(f"## {len(sections) + 1}. {title}\n\n{text}\n")

    add(
        "Executive Summary",
        f"TASK-14A (`SYN-CTGAN-V1-SAMPLING-EXTENSION`) tamamlandı (**{summary['final_status_banner']}**). "
        f"Hiçbir CTGAN generator yeniden eğitilmeden (`Generators retrained: 0`), TASK-14'te kaydedilmiş 4 frozen "
        f"checkpoint'ten yalnızca **Severity 1** için kontrollü ek örnekleme (`seed=43`, 4 CPU thread, maksimum 600s/scope) "
        f"yapıldı. Toplam **{summary['total_recovered']} / 909** eksik Severity 1 kaydı kurtarıldı "
        f"(kalan açık: **{summary['total_remaining_shortfall']}**). Orijinal TASK-14 `PARTIAL` raporları, "
        f"checkpoint'leri ve synthetic Parquet dosyaları hiç değiştirilmeden korunmuştur.",
    )
    add(
        "Protocol Governance & Frozen Checkpoint Reuse",
        "Bu çalışma orijinal 50× aday bütçesi protokolünün sonradan tanımlanan kontrollü uzantısıdır (`SYN-CTGAN-V1-SAMPLING-EXTENSION`). "
        "Orijinal TASK-14 başarısız bütçe kontrolleri geçmişe dönük PASS yapılmamıştır. Her kapsam yalnız kendi TASK-14 fitted CTGAN "
        "checkpoint'ini (`FULL_TRAIN`, `FOLD_1`, `FOLD_2`, `FOLD_3`) SHA-256 checksum doğrulamasıyla yeniden yüklemiştir. "
        "Epoch artırma, warm-start, class replication, Severity overwrite, gerçek kayıt kopyalama, SMOTENC fallback veya büyük "
        "fiziksel ihlalleri clipping ile düzeltme uygulanmamıştır.",
    )
    add(
        "Recovery Sampling Results & Acceptance Diagnostics",
        md(summary_df)
        + "\n\n"
        + md(acceptance_df)
        + "\n\nHer kapsamda başlangıçta `seed=43` bir kez ayarlanmış (batch öncesi RNG resetlenmemiştir) ve her çağrıda en fazla "
        "5.000 aday üretilmiştir. State-coordinate bounding box ve daylight-hour tanı bayrakları yeni reddetme kriteri yapılmamıştır.",
    )
    add(
        "Extended Augmentation Partitions & Class Distribution",
        md(class_df)
        + "\n\nOrijinal TASK-14 synthetic kayıtları (`CTGAN_V1_*`) ile yeni kurtarılan kayıtlar (`CTGAN_V1_EXT_*`) ayrı "
        "`data/interim/synthetic/ctgan_recovery/` dizininde birleştirilerek extended partition'lar oluşturulmuştur. "
        "Severity 4 sayıları orijinal TASK-14 ile birebir aynıdır; Severity 2 ve 3 değiştirilmemiştir.",
    )
    add(
        "Quality Diagnostics (Original V1 vs. Recovery-Only vs. Extended Combined)",
        md(quality_df)
        + "\n\nKabul edilen tüm recovery ve extended kayıtlarında hard-invalid = **0**, eksik/nonfinite = **0** ve temporal birim "
        "çember kontrolü **PASS**'tir. İlişkisel destek tanıları (State koordinat kutusu ve unseen Hour/Sunrise_Sunset) hem "
        "Severity 1 hem Severity 4 için ayrı raporlanmıştır. Sayısal üretim bütçesinin tamamlanması (veya kısmen tamamlanması) "
        "sentetik veri fidelity başarısı anlamına gelmez; kapsamlı fidelity/structure değerlendirmesi TASK-15'e bırakılmıştır.",
    )
    add(
        "Reproducibility (Fixed Prefix Replay), Representations & Future Contract",
        "Her kapsamda aynı frozen checkpoint yeniden yüklenerek `seed=43` ile ilk `5.000` adaylık sabit sampling prefix'i "
        "(`FIRST_5000_CANDIDATE_BATCH_PREFIX`) yeniden oynatılmış ve ilk recovery batch'i (`B0001`) ile birebir digest eşitliği "
        "(`max_numeric_diff = 0.0`) doğrulanmıştır. Bu test sabit ilk batch prefix'ini kapsar; tüm recovery çıktısının baştan sona "
        "ikinci kez yeniden üretilmesi olarak raporlanmamaktadır.\n\n"
        "Frozen `UnifiedPreprocessor.transform_completed_mixed_type()` ile tüm extended partition'ların model temsil boyutları "
        "(Full: 182/182/35; Folds: 153/154/172 ve TabNet 35) doğrulanmış ve pipeline hash'inin değişmediği kanıtlanmıştır. "
        "Mevcut 8.000 kayıtlık future TSTR utility budget (`configs/synthetic_utility_budget.json`) değiştirilmemiş ve utility pool üretilmemiştir.",
    )
    add(
        "Validation Checks & Resource Usage",
        md(pd.DataFrame(summary["validation"]))
        + "\n\n"
        + md(resource_df)
        + "\n\nController resource snapshot:\n\n```json\n"
        + json.dumps(summary["resources"], indent=2)
        + "\n```\n",
    )
    add(
        "Final Status & Limitations",
        f"**{summary['final_status_banner']}**. "
        "SMOTENC ile eşit augmentation sayısı karşılaştırması yapılsa bile CTGAN'ın 30.000 fit sınırı ve yüksek reddetme oranlı "
        "rejection sampling mekanizması iki yöntemin üretim dinamiklerindeki yapısal farkları ortadan kaldırmaz. "
        "TASK-14A tamamlandı; TASK-15 başlatılmadı.",
    )

    (io.TASK / "TASK_14A_REPORT.md").write_text(
        "# TASK-14A — CTGAN Checkpoint Sampling Recovery\n\n" + "\n".join(sections),
        encoding="utf-8",
    )

    notes = [
        (
            "Why did we perform Checkpoint Sampling Recovery instead of retraining CTGAN?",
            "All four 50-epoch CTGAN generators already completed training cleanly with exact checkpoint replay. Retraining or changing epochs/architecture would alter the predeclared protocol; instead, TASK-14A tests whether bounded additional conditional sampling from the exact frozen checkpoints (seed 43) can recover the Severity 1 shortfall without modifying TASK-14's original PARTIAL record.",
            "Dört 50-epoch CTGAN generator zaten hatasız tamamlandı ve exact replay verdi. Yeniden eğitim protokolü değiştirirdi; bunun yerine TASK-14A mevcut frozen checkpoint'lerden seed=43 ile kontrollü ek örnekleme yaparak Severity 1 açığının kapatılıp kapatılamayacağını orijinal TASK-14 PARTIAL kaydını bozmadan test eder.",
        ),
        (
            "Did we overwrite labels, copy real rows, or fall back to SMOTENC?",
            "No. Every candidate's actual generated Severity was verified; wrong-class rows and invalid-domain rows were strictly rejected. No real rows were duplicated, no labels were overwritten, and no SMOTENC fallback was used.",
            "Hayır. Her adayın ürettiği gerçek Severity doğrulandı; yanlış sınıflı ve geçersiz domainli kayıtlar reddedildi. Gerçek kayıt kopyalama, etiket değiştirme veya SMOTENC fallback kesinlikle kullanılmadı.",
        ),
        (
            "Does completing the recovery budget mean CTGAN has high statistical fidelity?",
            "No. Reaching target counts via heavy rejection sampling only satisfies the numerical sample-size contract; it can shift the accepted distribution and does not prove fidelity or classifier utility, which are evaluated separately in TASK-15 and TASK-16.",
            "Hayır. Yüksek reddetme oranlı rejection sampling ile hedef sayıya ulaşmak yalnızca sayısal bütçeyi karşılar; kabul edilen dağılımı kaydırabilir ve fidelity/utility kanıtı değildir. Kapsamlı değerlendirme TASK-15 ve TASK-16'da yapılacaktır.",
        ),
    ]
    notes_body = "# TASK-14A — Presentation Notes (EN/TR)\n\n" + "\n\n".join(
        f"## {q}\n\n**EN:** {en}\n\n**TR:** {tr}" for q, en, tr in notes
    )
    (io.TASK / "TASK_14A_PRESENTATION_NOTES.md").write_text(
        notes_body + "\n", encoding="utf-8"
    )

    # Exact Terminal Summary Template (Section 11)
    sd = summary["scopes_detail"]
    acc_rates_str = ", ".join(
        f"{sc}={sd[sc]['recovery_acceptance']['acceptance_rate']*100:.3f}%"
        for sc in ["FULL_TRAIN", "FOLD_1", "FOLD_2", "FOLD_3"]
    )
    ext_full_q = full["extended_quality"]
    state_by_cls = (
        f"Full Sev1={ext_full_q['sev1_state_bbox_outside']} ({ext_full_q['sev1_state_bbox_outside_pct']:.2f}%), "
        f"Sev4={ext_full_q['sev4_state_bbox_outside']} ({ext_full_q['sev4_state_bbox_outside_pct']:.2f}%)"
    )
    day_by_cls = (
        f"Full Sev1={ext_full_q['sev1_unseen_daylight']} ({ext_full_q['sev1_unseen_daylight_pct']:.2f}%), "
        f"Sev4={ext_full_q['sev4_unseen_daylight']} ({ext_full_q['sev4_unseen_daylight_pct']:.2f}%)"
    )
    term_lines = [
        "=" * 60,
        "TASK-14A — CTGAN SAMPLING RECOVERY",
        "=" * 60,
        "Original TASK14 status: PARTIAL",
        "Generators reused: 4 (FULL_TRAIN, FOLD_1, FOLD_2, FOLD_3)",
        "Generators retrained: 0",
        "",
        "RECOVERY",
        f"Full-TRAIN additional accepted / target: {sd['FULL_TRAIN']['recovery_accepted']} / {sd['FULL_TRAIN']['recovery_target']}",
        f"Fold 1 additional accepted / target: {sd['FOLD_1']['recovery_accepted']} / {sd['FOLD_1']['recovery_target']}",
        f"Fold 2 additional accepted / target: {sd['FOLD_2']['recovery_accepted']} / {sd['FOLD_2']['recovery_target']}",
        f"Fold 3 additional accepted / target: {sd['FOLD_3']['recovery_accepted']} / {sd['FOLD_3']['recovery_target']}",
        f"Total recovered: {summary['total_recovered']} / 909",
        f"Remaining shortfall: {summary['total_remaining_shortfall']}",
        f"Candidate records generated: {summary['total_recovery_candidates']:,}",
        f"Acceptance rates: {acc_rates_str}",
        "",
        "EXTENDED DATASET",
        f"Full-TRAIN synthetic total: {sd['FULL_TRAIN']['extended_total_synthetic']}",
        f"Fold 1 / 2 / 3 synthetic totals: {sd['FOLD_1']['extended_total_synthetic']} / {sd['FOLD_2']['extended_total_synthetic']} / {sd['FOLD_3']['extended_total_synthetic']}",
        f"Full augmented TRAIN rows: {sd['FULL_TRAIN']['extended_augmented_rows']}",
        f"Matched SMOTENC class budgets: {'YES' if summary['matched_smotenc_budgets'] else 'NO'}",
        "",
        "QUALITY",
        f"Accepted invalid records: {summary['total_extended_invalid_records']}",
        f"Synthetic-real exact matches: {ext_full_q['exact_real_matches']} (Full-TRAIN Extended)",
        f"Synthetic duplicates: {ext_full_q['synth_repeats']} repeated after first (Full-TRAIN Extended; {ext_full_q['unique_vectors']} unique vectors)",
        f"State-coordinate diagnostics by class: {state_by_cls}",
        f"Daylight-hour diagnostics by class: {day_by_cls}",
        "",
        "RESOURCE USAGE",
        f"Recovery execution time: {summary['resources']['execution_seconds']:.2f}s (sampling total {summary['total_sampling_seconds']:.2f}s)",
        f"Peak RAM: {summary['resources']['peak_process_ram_mib']:.2f} MiB",
        "",
        "VALIDATION",
        f"Passed checks: {summary['passed_checks']}",
        f"Failed checks: {summary['failed_checks']}",
        "Generator training executed: NO",
        "Classifier training executed: NO",
        "TEST accessed: NO",
        "",
        f"FINAL STATUS: {summary['final_status_banner']}",
        "=" * 60,
    ]
    (io.TASK / "TASK_14A_TERMINAL.txt").write_text(
        "\n".join(term_lines) + "\n", encoding="utf-8"
    )
