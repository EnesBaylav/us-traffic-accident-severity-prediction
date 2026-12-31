"""TASK-05 quality presentation figures, built solely from audit summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures/quality"


def create(totals, numerical, categorical, quality, eligibility, decisions):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    names = []

    def save(fig, name, note):
        fig.text(0.5, -0.055, note, ha="center", fontsize=9)
        fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    labels = [
        "Exact duplicate groups",
        "Excess exact rows",
        "Duplicate ID groups",
        "Strong incident candidate groups",
        "Boundary relaxed candidate pairs",
    ]
    values = [
        totals["exact_groups"],
        totals["exact_excess"],
        totals["duplicate_id_groups"],
        totals["strong_candidate_groups"],
        totals["boundary_relaxed_pairs"],
    ]
    bars = ax.barh(labels, values, color=["#5470a0"] * 3 + ["#c68a42"] * 2)
    ax.bar_label(bars, padding=4)
    ax.set(
        title="Duplicate Records and Incident Candidates",
        xlabel="Groups / excess rows / pairs as labeled",
        xlim=(0, max(values + [1]) * 1.18),
    )
    save(
        fig,
        "duplicate_issue_distribution",
        "Full raw population | Relaxed pairs: split-boundary windows only | Counts are different issue categories",
    )
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, kind, color in zip(
        axs, ["HARD_INVALID", "SUSPICIOUS"], ["#aa4f50", "#c68a42"]
    ):
        data = (
            numerical[numerical.rule_type.eq(kind)]
            .groupby("feature")
            .affected_count.sum()
        )
        bars = ax.barh(data.index, data.values, color=color)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set(
            title=kind.replace("_", " ").title() + " Numerical Values",
            xlabel="Rule hits",
            xlim=(0, max(list(data.values) + [1]) * 1.3),
        )
    save(
        fig,
        "numerical_validity_issues",
        "Full raw population | Hard bounds and unverified operational references remain separate | No values changed",
    )
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    rare = quality[
        quality.feature.isin(
            [
                "Turning_Loop",
                "Roundabout",
                "Bump",
                "Traffic_Calming",
                "No_Exit",
            ]
        )
    ]
    proportions = rare.minority_value_proportion.fillna(0) * 100
    bars = ax.barh(rare.feature, proportions, color="#16898a")
    ax.bar_label(bars, labels=[f"{v:.4f}%" for v in proportions], padding=4)
    ax.axvline(
        0.1, ls="--", color="#aa4f50", label="0.1% diagnostic reference"
    )
    ax.set(
        title="Rare Boolean Features in Training Population",
        xlabel="Minority-value share among nonmissing records (%)",
        xlim=(0, max(list(proportions) + [0.1]) * 1.5),
    )
    ax.legend(loc="lower right")
    save(
        fig,
        "boolean_feature_rarity",
        "TRAIN raw population | Near-zero variance is diagnostic, not an automatic deletion rule",
    )
    data = (
        eligibility.groupby("partition")
        .first()
        .reindex(["TRAIN", "VALIDATION", "TEST"])
    )
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    x = list(range(3))
    left = ax.bar(
        [v - 0.2 for v in x],
        data.original_population,
        width=0.4,
        label="Original population",
        color="#5470a0",
    )
    right = ax.bar(
        [v + 0.2 for v in x],
        data.eligible_population,
        width=0.4,
        label="Proposed eligible population",
        color="#16898a",
    )
    ax.bar_label(
        left,
        labels=[f"{int(v):,}" for v in data.original_population],
        padding=3,
        fontsize=9,
    )
    ax.bar_label(
        right,
        labels=[f"{int(v):,}" for v in data.eligible_population],
        padding=14,
        fontsize=9,
    )
    ax.set(
        xticks=x,
        xticklabels=data.index,
        title="Before vs. Proposed Quality Eligibility",
        ylabel="Real records",
    )
    ax.margins(y=0.2)
    ax.legend()
    save(
        fig,
        "quality_eligibility_by_partition",
        "Original accepted windows | Exclusion manifest applied analytically only | No cleaned/sampled dataset produced",
    )
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    counts = decisions.decision.value_counts().sort_values()
    bars = ax.barh(counts.index, counts.values, color="#16898a")
    ax.bar_label(bars, padding=4)
    ax.set(
        title="Data Quality Decision Register",
        xlabel="Number of issue categories, not affected records",
        xlim=(0, max(counts) * 1.4),
    )
    save(
        fig,
        "data_quality_decisions",
        "Proposed actions only | Overlapping affected rows/cells must not be added as unique totals",
    )
    return names
