"""English 300 DPI presentation charts from TASK-06 aggregate tables only."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "reports/figures/sampling"


def create(shape, classes, representation):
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
        fig.text(0.5, -0.045, note, ha="center", fontsize=9)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    bars = ax.bar(
        ["Original real population", "Working real sample"],
        [7728394, 250000],
        color=["#5470a0", "#16898a"],
    )
    ax.bar_label(bars, labels=["7,728,394", "250,000"], padding=5)
    ax.set(
        title="Original vs. Working Dataset",
        ylabel="Real source records",
        ylim=(0, 9000000),
    )
    save(
        fig,
        "dataset_size_comparison",
        "No synthetic records | Reduction in record count does not imply measured training speedup",
    )
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    colors = ["#5470a0", "#16898a", "#c68a42"]
    starts = pd.to_datetime(["2016-01-01", "2020-05-01", "2022-01-01"])
    ends = pd.to_datetime(["2020-05-01", "2022-01-01", "2023-04-01"])
    for i, r in enumerate(shape.itertuples()):
        ax.barh(
            r.partition,
            (ends[i] - starts[i]).days,
            left=starts[i],
            color=colors[i],
        )
        ax.text(
            starts[i] + (ends[i] - starts[i]) / 2,
            i,
            f"{r.rows:,} real records",
            ha="center",
            va="center",
            color="white",
            weight="bold",
        )
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set(
        title="Realized Temporal Train / Validation / Test Split",
        xlabel="Recorded event start time",
    )
    save(
        fig,
        "temporal_split_realized",
        "Start-inclusive, end-exclusive accepted windows | Seed 42 within each partition | No random partition reassignment",
    )
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for ax, p, color in zip(axs, ["TRAIN", "VALIDATION", "TEST"], colors):
        d = classes.loc[classes.partition.eq(p)]
        x = np.arange(4)
        ax.bar(
            x - 0.19,
            d.population_percentage,
            width=0.38,
            label="Population",
            color="#b6c3d5",
        )
        bars = ax.bar(
            x + 0.19,
            d.observed_percentage,
            width=0.38,
            label="Selected sample",
            color=color,
        )
        ax.bar_label(
            bars,
            labels=[f"{v:.2f}%" for v in d.observed_percentage],
            padding=3,
            fontsize=8,
        )
        ax.set(
            title=p,
            xticks=x,
            xticklabels=d.Severity,
            ylabel="Class share (%)",
            xlabel="Severity",
            ylim=(0, 105),
        )
    axs[0].legend(fontsize=9)
    save(
        fig,
        "sample_class_distribution",
        "Marginal class support only | Expected counts and realized counts remain distinct | No class quotas",
    )
    rep = pd.DataFrame(representation)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, p in zip(axs, ["TRAIN", "VALIDATION"]):
        d = rep.loc[rep.partition.eq(p) & rep.variable.eq("Source")]
        x = np.arange(len(d))
        ax.bar(
            x - 0.2,
            d.population_percentage.astype(float),
            width=0.4,
            label="Eligible population",
            color="#5470a0",
        )
        ax.bar(
            x + 0.2,
            d.sample_percentage,
            width=0.4,
            label="Selected sample",
            color="#16898a",
        )
        ax.set(
            title=p,
            xticks=x,
            xticklabels=d.value,
            ylabel="Source share (%)",
            ylim=(0, 100),
        )
        ax.legend(fontsize=9)
    save(
        fig,
        "population_vs_sample_distribution",
        "Development partitions only | Population Source marginals reused from TASK-03 monthly aggregates",
    )
    return names
