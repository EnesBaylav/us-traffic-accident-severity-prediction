"""Four 300 DPI presentation figures from realized independent injections."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parents[1] / "reports/figures/injection"


def create(
    train, academic, summary, distribution, evaluation, scenario_masks, weather
):
    OUT.mkdir(parents=True, exist_ok=True)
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
        fig.text(0.5, -0.05, note, ha="center", fontsize=9)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    values = [100 * 237954 / 7250000, 100 * 124546 / 7250000]
    bars = axes[0].bar(
        ["Existing natural", "New controlled injection"],
        values,
        color=["#5470a0", "#c68a42"],
    )
    axes[0].bar_label(bars, labels=[f"{v:.4f}%" for v in values], padding=4)
    axes[0].set(
        title="Natural vs. Injected Missingness",
        ylabel="Share of 7,250,000 working cells (%)",
        ylim=(0, 5),
    )
    axes[1].bar(
        ["Before injection", "After injection"],
        [values[0], 5],
        color=["#5470a0", "#16898a"],
    )
    axes[1].axhline(5, ls="--", color="#aa4f50", label="5% scoped requirement")
    axes[1].set(
        title="29-feature Pre-engineering Compliance",
        ylabel="Natural + injected cells (%)",
        ylim=(0, 6.3),
    )
    axes[1].legend(fontsize=9)
    save(
        fig,
        "natural_vs_injected_missingness",
        "WORKING_DATASET_29: 250,000 real rows ×29 features | TRAIN-only injection | Timestamp and benchmark masks excluded | No engineered-35 PASS claim",
    )

    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    bars = ax.barh(
        distribution.feature, distribution.injected_cells, color="#16898a"
    )
    ax.bar_label(
        bars,
        labels=[
            f"{int(r.injected_cells):,} ({r.masking_percentage_among_eligible:.2f}% eligible)"
            for r in distribution.itertuples()
        ],
        padding=4,
        fontsize=9,
    )
    ax.set(
        title="Feature-level Academic Injection Distribution",
        xlabel="Realized injected cells",
        xlim=(0, distribution.injected_cells.max() * 1.55),
    )
    save(
        fig,
        "feature_level_injection_distribution",
        "TRAIN n=150,000 | 124,546 unique cells from 424,324 eligible weather numerical cells | Seed 42, uniform sampling without replacement; no quotas",
    )

    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    features = distribution.feature.tolist()
    before = [100 * train[f].isna().mean() for f in features] + [
        100 * train.isna().values.mean()
    ]
    after = [100 * academic[f].isna().mean() for f in features] + [
        100 * academic.isna().values.mean()
    ]
    x = np.arange(8)
    ax.barh(
        x - 0.18,
        before,
        height=0.36,
        color="#5470a0",
        label="Original guarded",
    )
    ax.barh(
        x + 0.18,
        after,
        height=0.36,
        color="#c68a42",
        label="Guarded + academic injection",
    )
    ax.set(
        yticks=x,
        yticklabels=features + ["All 29 features"],
        title="Before and After Academic Injection",
        xlabel="Missing cells (%)",
        xlim=(0, 105),
    )
    ax.legend(loc="lower right")
    save(
        fig,
        "before_after_academic_injection",
        "TRAIN n=150,000 | 29-feature denominator for overall rate | Separate derived view; original guarded values and membership remain unchanged",
    )

    positions = np.sort(
        np.random.default_rng(42).choice(
            len(evaluation), size=min(2000, len(evaluation)), replace=False
        )
    )
    ids = evaluation.index[positions]
    fig, axes = plt.subplots(1, 3, figsize=(15, 8), layout="constrained")
    for ax, (name, mask) in zip(axes, scenario_masks.items()):
        display = evaluation.loc[ids, weather].isna().to_numpy(dtype=np.uint8)
        new = pd.DataFrame(False, index=ids, columns=weather)
        subset = mask.loc[mask.raw_row_index.isin(ids)]
        for feature in subset.feature_name.unique():
            new.loc[
                subset.loc[subset.feature_name.eq(feature), "raw_row_index"],
                feature,
            ] = True
        display[new.to_numpy()] = 2
        ax.imshow(
            display,
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(["#284d6a", "#e6e7e8", "#c68a42"]),
            vmin=0,
            vmax=2,
        )
        ax.set(
            title=name.replace("_", " "),
            xticks=np.arange(9),
            xticklabels=weather,
            ylabel="Shared evaluation visualization row",
        )
        ax.tick_params(axis="x", labelrotation=70, labelsize=8)
    fig.legend(
        handles=[
            Patch(facecolor="#284d6a", label="Observed"),
            Patch(facecolor="#e6e7e8", label="Existing missing"),
            Patch(facecolor="#c68a42", label="New scenario mask"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
    )
    save(
        fig,
        "mcar_mar_block_missingness_patterns",
        f"Internal evaluation n={len(evaluation):,}; shared visualization n={len(ids):,} | Independent scenarios from original guarded source | No imputation/reconstruction performance measured",
    )
    return names
