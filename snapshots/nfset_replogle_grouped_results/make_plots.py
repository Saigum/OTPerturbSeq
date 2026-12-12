#!/usr/bin/env python3
"""Create comparison plots from the grouped Replogle benchmark summaries."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PLOT_DIR = ROOT / "plots"

MODEL_LABELS = {
    "baseline": "OTGenePert",
    "retrieval_composed_delta": "Composed delta",
    "retrieval_full": "Full retrieval",
    "retrieval_graph_mixed_prior": "Graph-mixed prior",
    "retrieval_no_prior": "No prior",
    "retrieval_only": "Retrieval only",
    "retrieval_only_metric_pretrain_finetune": "Metric finetune",
    "retrieval_only_metric_pretrain_finetune_long": "Metric finetune (long)",
    "retrieval_only_metric_pretrain_freeze": "Metric freeze",
    "retrieval_only_metric_pretrain_freeze_long": "Metric freeze (long)",
    "retrieval_uniform_fusion": "Uniform fusion",
    "txpert_native": "TxPert",
}

# Kept in a fixed order so every figure is directly comparable.
MODELS = list(MODEL_LABELS)
COLORS = dict(zip(MODELS, plt.get_cmap("tab20").colors[: len(MODELS)]))
METRICS = [
    ("test/pseudo_bulked_delta_pcc", "Pseudo-bulk Δ PCC", True),
    ("test/pseudo_bulked_delta_pcc_de", "DE pseudo-bulk Δ PCC", True),
    ("test/pseudo_bulked_pcc", "Pseudo-bulk PCC", True),
    ("test/pseudo_bulked_pcc_de", "DE pseudo-bulk PCC", True),
    ("test/de_mse", "DE MSE", False),
    ("test/mse", "MSE", False),
    ("test/wass2_dist", "Wasserstein-2 distance", False),
]


def read_summary() -> list[dict[str, str]]:
    with (ROOT / "summary_metrics.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def value(row: dict[str, str], key: str) -> float:
    text = row.get(key, "")
    return float(text) if text else float("nan")


def metric_value(row: dict[str, str], metric: str, statistic: str) -> float:
    """Return a comparable metric, accounting for TxPert's native naming."""
    if row["model"] == "txpert_native" and metric == "test/pseudo_bulked_delta_pcc":
        # Prefer the recalculated shared metric; old reports only have TxPert's
        # native test_pearson_delta field, which is an equivalent fallback.
        shared = value(row, f"{metric}_{statistic}")
        return shared if np.isfinite(shared) else value(row, f"test_pearson_delta_{statistic}")
    return value(row, f"{metric}_{statistic}")


def model_rows(rows: list[dict[str, str]], dataset: str) -> list[dict[str, str]]:
    lookup = {row["model"]: row for row in rows if row["dataset"] == dataset}
    return [lookup[model] for model in MODELS if model in lookup]


def plot_dataset(rows: list[dict[str, str]], dataset: str) -> None:
    entries = model_rows(rows, dataset)
    labels = [MODEL_LABELS[row["model"]] for row in entries]
    y = np.arange(len(entries))
    fig, axes = plt.subplots(2, 4, figsize=(18, 11), sharey=True)
    axes = axes.ravel()

    for ax, (metric, title, higher_better) in zip(axes, METRICS):
        means = np.array([metric_value(row, metric, "mean") for row in entries])
        stds = np.array([metric_value(row, metric, "std") for row in entries])
        valid = np.isfinite(means)
        ax.errorbar(means[valid], y[valid], xerr=stds[valid], fmt="none", ecolor="#3f3f3f", capsize=3, zorder=1)
        ax.scatter(means[valid], y[valid], s=65, c=[COLORS[entries[i]["model"]] for i in np.flatnonzero(valid)], zorder=2)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("higher is better" if higher_better else "lower is better", fontsize=9)
        ax.grid(axis="x", alpha=0.25)
        ax.set_yticks(y, labels, fontsize=9)
        ax.invert_yaxis()

    axes[-1].axis("off")
    fig.suptitle(f"{dataset.replace('_', ' ').upper()}: mean ± SD across completed folds", fontsize=15, weight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PLOT_DIR / f"{dataset}_metric_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(PLOT_DIR / f"{dataset}_metric_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_rankings(rows: list[dict[str, str]]) -> None:
    datasets = sorted({row["dataset"] for row in rows})
    ranking_metrics = METRICS[:6]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for ax, (metric, title, higher_better) in zip(axes.ravel(), ranking_metrics):
        for dataset, marker in zip(datasets, ("o", "s", "^", "D")):
            entries = model_rows(rows, dataset)
            ranked = [(row, metric_value(row, metric, "mean")) for row in entries]
            ranked = [(row, score) for row, score in ranked if np.isfinite(score)]
            ranked.sort(key=lambda item: item[1], reverse=higher_better)
            for rank, (row, _) in enumerate(ranked, start=1):
                ax.scatter(rank, MODEL_LABELS[row["model"]], marker=marker, s=65, color=COLORS[row["model"]])
        ax.set_title(title, weight="bold")
        ax.set_xlabel("rank (1 = best)")
        ax.set_xlim(0.5, len(MODELS) + 0.5)
        ax.set_xticks(range(1, len(MODELS) + 1))
        ax.grid(axis="x", alpha=0.25)

    handles = [plt.Line2D([], [], marker=m, linestyle="", color="#444", label=d.replace("replogle_", "").replace("_", " ").upper()) for d, m in zip(datasets, ("o", "s", "^", "D"))]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("Per-dataset model ranks", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(PLOT_DIR / "model_rankings_across_datasets.png", dpi=220, bbox_inches="tight")
    fig.savefig(PLOT_DIR / "model_rankings_across_datasets.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_dataset_bars(rows: list[dict[str, str]], dataset: str) -> None:
    """Plot the raw metric values as bars for direct model-by-model comparison."""
    # Exclude methods without any of the selected metrics (e.g. TxPert's native
    # report has a different metric schema) rather than leaving empty categories.
    entries = [
        row for row in model_rows(rows, dataset)
        if any(np.isfinite(metric_value(row, metric, "mean")) for metric, _, _ in METRICS)
    ]
    fig, axes = plt.subplots(2, 4, figsize=(22, 12))
    axes = axes.ravel()

    for ax, (metric, title, higher_better) in zip(axes, METRICS):
        means = np.array([metric_value(row, metric, "mean") for row in entries])
        stds = np.array([metric_value(row, metric, "std") for row in entries])
        valid = np.isfinite(means)
        shown = np.flatnonzero(valid)
        x = np.arange(len(shown))
        ax.bar(
            x, means[valid], yerr=stds[valid], capsize=3,
            color=[COLORS[entries[i]["model"]] for i in shown],
            edgecolor="white", linewidth=0.7,
        )
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_ylabel("mean across folds")
        ax.set_xticks(x, [MODEL_LABELS[entries[i]["model"]] for i in shown], rotation=55, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.text(0.99, 0.96, "higher is better" if higher_better else "lower is better", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color="#555")

    axes[-1].axis("off")
    fig.suptitle(f"{dataset.replace('_', ' ').upper()}: metric comparison by model", fontsize=16, weight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOT_DIR / f"{dataset}_metric_barplots.png", dpi=220, bbox_inches="tight")
    fig.savefig(PLOT_DIR / f"{dataset}_metric_barplots.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(exist_ok=True)
    rows = read_summary()
    for dataset in sorted({row["dataset"] for row in rows}):
        plot_dataset(rows, dataset)
    plot_dataset_bars(rows, "replogle_k562_essential")
    plot_rankings(rows)


if __name__ == "__main__":
    main()
