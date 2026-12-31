"""Matplotlib presentation grids for TASK-03."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "reports/tables"
OUT = ROOT / "reports/figures/eda"
COLORS = ["#5470a0", "#16898a", "#dc9449", "#965f9d"]


def generate(
    s,
    num,
    cats,
    bools,
    weather,
    month,
    source,
    raw,
    availability,
    delta,
    effects,
    conditional,
    population,
):
    outputs = []
    sample_note = f"DEVELOPMENT_EDA_SAMPLE | 2016–2021 | n={len(s):,}"
    full_note = f"DEVELOPMENT_PERIOD_FULL | 2016–2021 | n={population:,}"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def save(fig, name, note):
        fig.text(0.5, -0.045, note, ha="center", fontsize=8)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs.append(name + ".png")

    def grid(n=9):
        return plt.subplots(
            (n + 2) // 3,
            3,
            figsize=(14, 3.2 * ((n + 2) // 3)),
            layout="constrained",
        )

    def heat(matrix, name, title, note):
        fig, ax = plt.subplots(figsize=(11, 9), layout="constrained")
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set(
            xticks=range(len(matrix)),
            yticks=range(len(matrix)),
            xticklabels=matrix.columns,
            yticklabels=matrix.index,
            title=title,
        )
        ax.tick_params(axis="x", rotation=65)
        fig.colorbar(image, ax=ax, label="Correlation")
        save(fig, name, note)

    full = pd.read_csv(TABLE / "severity_distribution.csv").set_index(
        "Severity"
    )["count"]
    sample = s.Severity.value_counts().reindex([1, 2, 3, 4], fill_value=0)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, log in zip(axs, [False, True]):
        bars = ax.bar(full.index.astype(str), full, color=COLORS)
        if log:
            ax.set_yscale("log")
        ax.bar_label(
            bars, labels=[f"{v:,}" for v in full], padding=3, fontsize=9
        )
        ax.set(
            title="Severity Class Distribution"
            + (" (Log Scale)" if log else ""),
            xlabel="Reported traffic impact level",
            ylabel="Recorded incidents",
        )
        ax.margins(y=0.18)
    save(
        fig,
        "severity_class_distribution",
        "FULL_DATASET_EXISTING | n=7,728,394 | TASK-01",
    )
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    dev = month.groupby("Severity")["count"].sum().reindex([1, 2, 3, 4])
    x = np.arange(4)
    ax.bar(
        x - 0.2,
        dev / dev.sum() * 100,
        width=0.4,
        label="Development population",
        color="#5470a0",
    )
    ax.bar(
        x + 0.2,
        sample / sample.sum() * 100,
        width=0.4,
        label="EDA sample",
        color="#16898a",
    )
    ax.set(
        xticks=x,
        xticklabels=[1, 2, 3, 4],
        xlabel="Severity",
        ylabel="Share (%)",
        title="Population and Sample Class Shares",
    )
    ax.legend()
    save(
        fig,
        "sample_class_comparison",
        sample_note + f" | population n={population:,}",
    )

    monthly = (
        month.pivot(index="month", columns="Severity", values="count")
        .fillna(0)
        .reindex(columns=[1, 2, 3, 4], fill_value=0)
    )
    fig, axs = plt.subplots(3, 1, figsize=(14, 10), layout="constrained")
    monthly.sum(axis=1).plot(ax=axs[0], color="#16898a")
    monthly.div(monthly.sum(axis=1), axis=0).mul(100).plot.area(
        ax=axs[1], color=COLORS
    )
    monthly[1].plot(ax=axs[2], color=COLORS[0])
    for ax, title, ylabel in zip(
        axs,
        [
            "Monthly Recorded Incidents",
            "Monthly Severity Shares",
            "Monthly Severity 1 Records",
        ],
        ["Records", "Share (%)", "Records"],
    ):
        ax.set(title=title, xlabel="Recorded month", ylabel=ylabel)
    save(fig, "monthly_temporal_grid", full_note)
    hour = (
        pd.read_csv(TABLE / "hourly_distribution.csv")
        .groupby("hour")["count"]
        .sum()
    )
    day = (
        pd.read_csv(TABLE / "weekday_distribution.csv")
        .groupby("weekday")["count"]
        .sum()
    )
    heatdata = (
        pd.read_csv(TABLE / "eda_hour_day_distribution.csv")
        .pivot(index="weekday", columns="hour", values="count")
        .fillna(0)
    )
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    hour.plot.bar(ax=axs[0, 0], color="#16898a")
    day.plot.bar(ax=axs[0, 1], color="#16898a")
    axs[0, 1].set_xticklabels(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=0
    )
    im = axs[1, 0].imshow(heatdata, aspect="auto", cmap="YlGnBu")
    axs[1, 0].set(
        title="Hour–Day Recorded Incidents",
        xlabel="Recorded hour",
        ylabel="Weekday (Mon=0)",
    )
    fig.colorbar(im, ax=axs[1, 0], label="Records")
    pd.read_csv(TABLE / "eda_month_of_year_distribution.csv").plot.bar(
        x="month_of_year",
        y="count",
        ax=axs[1, 1],
        legend=False,
        color="#16898a",
    )
    for ax, title in zip(
        [axs[0, 0], axs[0, 1], axs[1, 1]],
        [
            "Hourly Recorded Incidents",
            "Day-of-Week Recorded Incidents",
            "Month-of-Year Recorded Incidents",
        ],
    ):
        ax.set(title=title, ylabel="Records")
    save(
        fig,
        "calendar_distribution_grid",
        full_note + " | timestamp time-zone convention unverified",
    )

    for central in [False, True]:
        fig, axs = grid(len(num))
        for ax, col in zip(axs.flat, num):
            values = s[col].dropna()
            limits = values.quantile([0.01, 0.99]).to_numpy()
            ax.hist(
                values,
                bins=40,
                range=tuple(limits)
                if central and limits[0] < limits[1]
                else None,
                color="#16898a",
            )
            ax.set(title=col, ylabel="Records")
        fig.suptitle(
            "Numerical Distributions — "
            + ("Central 1–99% View" if central else "Full Observed Range")
        )
        save(
            fig,
            "numerical_histograms_" + ("central" if central else "full"),
            sample_note + " | view limits only",
        )
    fig, axs = grid(len(num))
    for ax, col in zip(axs.flat, num):
        ax.boxplot(s[col].dropna(), vert=False, flierprops={"markersize": 2})
        ax.set(title=col, yticks=[])
    fig.suptitle("Numerical Boxplots — Full Observed Range")
    save(fig, "numerical_boxplots", sample_note)
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.barh(raw.attribute, raw.skewness, color="#16898a")
    ax.set(title="Numerical Feature Skewness", xlabel="Sample skewness")
    save(fig, "numerical_skewness", sample_note)
    fig, axs = grid(len(cats))
    for ax, col in zip(axs.flat, cats):
        s[col].fillna("MISSING").value_counts().head(
            8
        ).sort_values().plot.barh(ax=ax, color="#16898a")
        ax.set(title=col, xlabel="Records")
        ax.tick_params(labelsize=8)
    for ax in list(axs.flat)[len(cats) :]:
        ax.set_visible(False)
    fig.suptitle("Top Categorical Values")
    save(fig, "top_categorical_values", sample_note + " | top 8 per attribute")
    boolean = pd.read_csv(TABLE / "boolean_distribution_summary.csv")
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    axs[0].barh(boolean.attribute, boolean.true_percentage, color="#16898a")
    axs[0].set(
        title="Boolean True-Value Shares",
        xlabel="True / all sample records (%)",
    )
    rare = boolean[
        boolean.attribute.isin(
            ["Roundabout", "Bump", "Traffic_Calming", "Turning_Loop"]
        )
    ]
    axs[1].bar(rare.attribute, rare.true_count, color="#16898a")
    axs[1].tick_params(axis="x", rotation=30)
    axs[1].set(title="Rare Road Infrastructure", ylabel="True records")
    save(
        fig,
        "boolean_distribution_grid",
        sample_note + " | sample constancy differs from full-data constancy",
    )
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    axs[0].bar(availability["group"], availability["count"], color="#16898a")
    axs[0].tick_params(axis="x", rotation=25)
    axs[0].set(title="Weather Timestamp Availability", ylabel="Records")
    finite = delta.dropna()
    lo, hi = finite.quantile([0.01, 0.99])
    axs[1].hist(finite, bins=60, range=(lo, hi), color="#16898a")
    axs[1].axvline(0, color="#b34343", ls="--")
    axs[1].set(
        title="Weather Time Difference — Central 1–99% View",
        xlabel="Weather timestamp minus start (minutes)",
        ylabel="Records",
    )
    save(
        fig,
        "weather_availability_grid",
        sample_note + " | publication time unverified",
    )
    safe = s.loc[s._weather_safe]
    weather_num = [c for c in num if c in weather]
    fig, axs = grid(len(weather_num))
    for ax, col in zip(axs.flat, weather_num):
        limits = s[col].quantile([0.01, 0.99]).to_numpy()
        if limits[0] == limits[1]:
            limits = s[col].agg(["min", "max"]).to_numpy()
        ax.hist(
            s[col].dropna(),
            bins=30,
            range=tuple(limits),
            density=True,
            histtype="step",
            label="Raw sample",
        )
        ax.hist(
            safe[col].dropna(),
            bins=30,
            range=tuple(limits),
            density=True,
            histtype="step",
            label="Before/at",
        )
        ax.set(title=col, ylabel="Density")
    axs.flat[0].legend(fontsize=8)
    for ax in list(axs.flat)[len(weather_num) :]:
        ax.set_visible(False)
    fig.suptitle("Raw and Timestamp-Conditioned Weather Distributions")
    save(
        fig,
        "weather_conditional_distributions",
        sample_note + f" | timestamp-conditioned rows n={len(safe):,}",
    )
    for name, title in [
        ("pearson_correlation", "Pearson Correlation — Pairwise Complete"),
        ("spearman_correlation", "Spearman Correlation — Pairwise Complete"),
        ("eda_boolean_correlation", "Boolean Correlation — Pairwise Complete"),
        (
            "eda_weather_safe_pearson",
            "Timestamp-Conditioned Pearson Correlation",
        ),
    ]:
        matrix = pd.read_csv(TABLE / (name + ".csv"), index_col=0)
        heat(
            matrix,
            name,
            title,
            sample_note
            + (f" | before/at rows n={len(safe):,}" if "safe" in name else ""),
        )
    fig, axs = grid(len(num))
    for ax, col in zip(axs.flat, num):
        data = safe if col in weather else s
        groups = [
            data.loc[data.Severity.eq(cls), col].dropna()
            for cls in [1, 2, 3, 4]
        ]
        boxes = ax.boxplot(
            groups,
            tick_labels=[1, 2, 3, 4],
            showfliers=False,
            patch_artist=True,
        )
        for box, color in zip(boxes["boxes"], COLORS):
            box.set_facecolor(color)
        ax.set(title=col, xlabel="Severity")
    fig.suptitle("Numerical Distributions by Severity — Central Boxplot View")
    save(
        fig,
        "numerical_by_severity",
        sample_note
        + " | weather only before/at; fliers hidden, rows retained",
    )
    fig, axs = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    for ax, metric, title in zip(
        axs,
        ["eta_squared", "cramers_v_uncorrected"],
        ["Numerical Eta-Squared", "Categorical / Boolean Cramér’s V"],
    ):
        data = effects[effects.metric.eq(metric)].sort_values("value").tail(12)
        ax.barh(data.attribute, data.value, color="#16898a")
        ax.set(title=title, xlabel="Association measure")
    save(
        fig,
        "feature_target_association_grid",
        sample_note
        + " | separate metrics; weather only before/at; observational",
    )
    road = conditional[conditional.attribute.isin(bools)]
    pivot = (
        road[road.value.isin(["True", "1"])]
        .pivot(
            index="attribute",
            columns="Severity",
            values="percentage_within_value",
        )
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    pivot.reindex(columns=[1, 2, 3, 4], fill_value=0).plot.barh(
        stacked=True, color=COLORS, ax=ax
    )
    ax.set(
        title="Severity Shares Where Road Features Are True",
        xlabel="Share within true records (%)",
        ylabel="",
    )
    save(
        fig,
        "road_infrastructure_by_severity",
        sample_note + " | rare features may have few observations",
    )
    state = pd.read_csv(TABLE / "state_severity_distribution.csv")
    top = state.groupby("State")["count"].sum().nlargest(15)
    fig, axs = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    top.sort_values().plot.barh(ax=axs[0], color="#16898a")
    axs[0].set(
        title="Top 15 States by Recorded Incident Count", xlabel="Records"
    )
    pivot = (
        state.pivot(index="State", columns="Severity", values="count")
        .fillna(0)
        .loc[top.index]
    )
    pivot.div(pivot.sum(axis=1), axis=0).mul(100).plot.barh(
        stacked=True, color=COLORS, ax=axs[1]
    )
    axs[1].set(
        title="Severity Distribution in Top 15 States",
        xlabel="Share within state (%)",
    )
    save(
        fig,
        "state_distribution_grid",
        full_note + " | counts describe coverage, not accident risk",
    )
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    hb = ax.hexbin(
        s.Start_Lng,
        s.Start_Lat,
        gridsize=65,
        mincnt=1,
        bins="log",
        cmap="viridis",
    )
    ax.set(
        title="Recorded Accident Location Density",
        xlabel="Start longitude (degrees)",
        ylabel="Start latitude (degrees)",
    )
    fig.colorbar(hb, ax=ax, label="Records per hexagon (log scale)")
    save(fig, "location_density", sample_note + " | no exposure denominator")
    source_time = (
        source.groupby(["month", "Source"])["count"]
        .sum()
        .unstack(fill_value=0)
    )
    source_class = (
        source.groupby(["Source", "Severity"])["count"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=[1, 2, 3, 4], fill_value=0)
    )
    fig, axs = plt.subplots(2, 1, figsize=(14, 9), layout="constrained")
    source_time.plot.area(ax=axs[0])
    axs[0].set(
        title="Source Distribution over Time",
        ylabel="Records",
        xlabel="Recorded month",
    )
    source_class.div(source_class.sum(axis=1), axis=0).mul(100).plot.barh(
        stacked=True, color=COLORS, ax=axs[1]
    )
    axs[1].set(
        title="Severity Shares within Each Source",
        xlabel="Share (%)",
        ylabel="Source",
    )
    save(fig, "source_distribution_grid", full_note)
    return outputs
