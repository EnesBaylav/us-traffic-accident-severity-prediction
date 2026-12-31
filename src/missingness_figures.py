"""Full-TRAIN statistics; only the two matrices use a shared 2000-row view."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

OUT = Path(__file__).resolve().parents[1] / "reports/figures/missingness"


def create(masks, correlations, positions, features, rows, causes, patterns):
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
        fig.text(0.5, -0.045, note, ha="center", fontsize=9)
        fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        names.append(name + ".png")

    for view, key in [("Natural", "NATURAL_MISSING"), ("Guarded", "GUARDED")]:
        matrix = masks[key].iloc[positions]
        fig, ax = plt.subplots(figsize=(15, 7), layout="constrained")
        ax.imshow(
            matrix.to_numpy(),
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(["#284d6a", "#f1f3f5"]),
            vmin=0,
            vmax=1,
        )
        ax.set(
            title=view + " Missingness Matrix",
            xticks=np.arange(29),
            xticklabels=matrix.columns,
            ylabel="Plot row in shared seed-42 sample (not event-time order)",
        )
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
        ax.legend(
            handles=[
                Patch(facecolor="#284d6a", label="Observed"),
                Patch(
                    facecolor="#f1f3f5", edgecolor="#999999", label="Missing"
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 1.12),
            ncol=2,
        )
        save(
            fig,
            view.lower() + "_missingness_matrix",
            "TRAIN visualization n=2,000 of 150,000 | Identical rows/column order in both views | Analytical counts use all 150,000 rows",
        )

    for view in ["NATURAL", "GUARDED"]:
        corr = correlations[view]
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#dedede")
        fig, ax = plt.subplots(figsize=(13, 12), layout="constrained")
        im = ax.imshow(
            np.ma.masked_invalid(corr.to_numpy()), vmin=-1, vmax=1, cmap=cmap
        )
        ax.set(
            title=view.title() + " Missingness Correlation Heatmap",
            xticks=np.arange(29),
            yticks=np.arange(29),
            xticklabels=corr.columns,
            yticklabels=corr.index,
        )
        ax.tick_params(axis="x", labelrotation=70, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        for i in range(29):
            if np.isnan(corr.iloc[i, i]):
                ax.text(i, i, "N/A", ha="center", va="center", fontsize=6)
        fig.colorbar(
            im,
            ax=ax,
            shrink=0.7,
            label="Pearson / phi correlation of missingness indicators",
        )
        save(
            fig,
            view.lower() + "_missingness_correlation_heatmap",
            "TRAIN n=150,000 | Gray = N/A for constant missingness indicators (not zero correlation) | Guard-induced correlation is not collection-mechanism evidence",
        )

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), layout="constrained")
    specification = dict(
        distance="sqrt(2*(1-phi)): Euclidean chord distance of centered unit-norm variable missingness indicators",
        linkage="average",
        scope="Full TRAIN 150000 rows",
        constant_handling="Exclude constant indicators (all-observed or all-missing) from each linkage, list them explicitly",
    )
    for ax, view in zip(axes, ["NATURAL", "GUARDED"]):
        corr = correlations[view]
        active = corr.index[corr.notna().any(axis=1)].tolist()
        excluded = [c for c in corr.index if c not in active]
        specification[view] = dict(
            included_features=active, excluded_constant_features=excluded
        )
        if len(active) > 1:
            r = corr.loc[active, active].to_numpy()
            distance = np.sqrt(
                np.maximum(0, 2 * (1 - np.clip((r + r.T) / 2, -1, 1)))
            )
            np.fill_diagonal(distance, 0)
            links = linkage(
                squareform(distance, checks=True),
                method="average",
                optimal_ordering=True,
            )
            dendrogram(
                links,
                labels=active,
                orientation="right",
                ax=ax,
                leaf_font_size=9,
                color_threshold=0,
                above_threshold_color="#5470a0",
            )
            ax.set(xlabel="sqrt(2 × (1 − phi))")
            specification[view]["linkage_matrix"] = links.tolist()
        ax.set_title(view.title() + " Missingness Dendrogram")
    save(
        fig,
        "missingness_dendrogram",
        "TRAIN n=150,000 | Average linkage | Constant indicators excluded and listed in dendrogram_specification.json | Natural and guarded views remain separate",
    )

    train = features.loc[features.partition.eq("TRAIN")].set_index("feature")
    fig, ax = plt.subplots(figsize=(13, 11), layout="constrained")
    bottom = np.zeros(29)
    for column, label, color in [
        ("natural_missing_cells", "Natural", "#5470a0"),
        ("invalid_to_missing_cells", "Invalid", "#aa4f50"),
        ("timestamp_masked_cells", "Timestamp masked", "#c68a42"),
    ]:
        values = 100 * train[column].to_numpy() / 150000
        ax.barh(train.index, values, left=bottom, label=label, color=color)
        bottom += values
    ax.set(
        title="Feature-level Missingness by Exclusive Cause",
        xlabel="Missing cells / feature rows (%)",
        xlim=(0, 105),
    )
    ax.legend(loc="lower right")
    save(
        fig,
        "feature_level_missingness_percentages",
        "TRAIN n=150,000 | 29 base features | Diagnostic missingness categories never imply automatic deletion",
    )

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    cols = [
        "complete_rows",
        "rows_1_to_3_missing",
        "rows_4_to_8_missing",
        "rows_9_or_more_missing",
    ]
    x = np.arange(4)
    for i, (partition, color) in enumerate(
        [("TRAIN", "#5470a0"), ("VALIDATION", "#16898a")]
    ):
        r = rows.loc[rows.partition.eq(partition)].iloc[0]
        values = [100 * r[c] / r.total_rows for c in cols]
        bars = ax.bar(
            x + (-0.19 if i == 0 else 0.19),
            values,
            width=0.38,
            label=partition,
            color=color,
        )
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=4)
    ax.set(
        title="Row-level Missingness Distribution",
        xticks=x,
        xticklabels=["Complete", "1–3 missing", "4–8 missing", "9+ missing"],
        ylabel="Records (%)",
    )
    ax.margins(y=0.2)
    ax.legend()
    save(
        fig,
        "row_level_missingness_distribution",
        "Guarded 29-feature view | TRAIN n=150,000; VALIDATION n=50,000 | Row groups are disjoint; no rows removed",
    )

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    bottom = np.zeros(2)
    cause_data = causes.loc[causes.record_type.eq("CELL_CAUSE")]
    for cause, label, color in [
        ("NATURAL_MISSING", "Natural", "#5470a0"),
        ("INVALID_TO_MISSING", "Invalid", "#aa4f50"),
        ("TIMESTAMP_MASKED", "Timestamp masked", "#c68a42"),
        ("INJECTED_MISSING", "Injected (none)", "#16898a"),
    ]:
        values = []
        for partition in ["TRAIN", "VALIDATION"]:
            d = cause_data.loc[cause_data.partition.eq(partition)]
            denominator = d.cell_count.astype(int).sum()
            values.append(
                100
                * int(d.loc[d.cause.eq(cause), "cell_count"].item())
                / denominator
            )
        ax.bar(np.arange(2), values, bottom=bottom, label=label, color=color)
        for i, v in enumerate(values):
            if v > 3:
                ax.text(
                    i,
                    bottom[i] + v / 2,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                )
        bottom += values
    ax.set(
        title="Missingness Cause Distribution",
        xticks=[0, 1],
        xticklabels=["TRAIN", "VALIDATION"],
        ylabel="Share of missing cells (%)",
        ylim=(0, 110),
    )
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9
    )
    save(
        fig,
        "missingness_cause_distribution",
        "TRAIN n=150,000; VALIDATION n=50,000 | Denominator: guarded missing cells within each partition | Causes mutually exclusive",
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 11), layout="constrained")
    validation = (
        features.loc[features.partition.eq("VALIDATION")]
        .set_index("feature")
        .loc[train.index]
    )
    y = np.arange(29)
    for ax, column, title in zip(
        axes,
        ["natural_missing_percentage", "guarded_missing_percentage"],
        ["Natural Missingness", "Guarded Missingness"],
    ):
        ax.barh(
            y - 0.18,
            train[column],
            height=0.36,
            label="TRAIN",
            color="#5470a0",
        )
        ax.barh(
            y + 0.18,
            validation[column],
            height=0.36,
            label="VALIDATION",
            color="#16898a",
        )
        ax.set(
            title=title,
            yticks=y,
            yticklabels=train.index,
            xlabel="Feature missingness (%)",
            xlim=(0, 105),
        )
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(loc="lower right")
    save(
        fig,
        "train_validation_missingness",
        "TRAIN n=150,000; VALIDATION n=50,000 | 29 base features | No imputer/encoder/scaler fit on VALIDATION",
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, view, color in zip(
        axes, ["NATURAL", "GUARDED"], ["#5470a0", "#c68a42"]
    ):
        p = patterns.loc[patterns.view.eq(view)].head(8)
        labels = [
            f"Pattern {r.rank}: {r.missing_feature_count} missing"
            for r in p.itertuples()
        ]
        bars = ax.barh(labels, p.percentage, color=color)
        ax.bar_label(
            bars, labels=[f"{v:.1f}%" for v in p.percentage], padding=4
        )
        ax.invert_yaxis()
        ax.set(
            title=view.title() + " Missingness Patterns",
            xlabel="TRAIN records (%)",
            xlim=(0, max(p.percentage) * 1.2),
        )
    save(
        fig,
        "top_missingness_patterns",
        "TRAIN n=150,000 | Full pattern definitions in missingness_patterns.csv | Bitstrings are audit summaries, not encoded model inputs",
    )
    return names, specification
