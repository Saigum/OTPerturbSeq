#!/usr/bin/env python3
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
import numpy as np


ROOT = Path(__file__).resolve().parent
BASE_SUMMARY_CSV = ROOT / "merged_fullset_summary.csv"
NORMAN_BASELINE_METRICS = ROOT.parent / "norman_baseline_single_gene" / "run_output" / "ot_gene_pert_metrics.json"

VARIANT_ORDER = ["baseline", "retrieval"]
VARIANT_LABELS = {"baseline": "Baseline", "retrieval": "Retrieval Prior"}
VARIANT_COLORS = {"baseline": "#4C78A8", "retrieval": "#F58518"}

METRIC_LABELS = {
    "test/mse": "MSE",
    "test/de_mse": "DE MSE",
    "test/pseudo_bulked_pcc": "Pseudo-bulk PCC",
    "test/pseudo_bulked_pcc_de": "Pseudo-bulk PCC DE",
    "test/pseudo_bulked_delta_pcc": "Delta PCC",
    "test/pseudo_bulked_delta_pcc_de": "Delta PCC DE",
    "test/signflip_percentage": "Signflip %",
    "test/singflip_percentage_de": "DE Signflip %",
    "test/wass2_dist": "W2 Distance",
    "test/emd_dist": "EMD Distance",
    "test/sinkhorn_dist": "Sinkhorn Distance",
    "test/sliced_wasserstein_dist": "Sliced Wasserstein",
    "test/mmd": "MMD",
    "ot_gene_pert/train_loss_final": "Train Loss",
    "ot_gene_pert/val_loss_final": "Val Loss",
}

LOWER_IS_BETTER = {
    "test/mse",
    "test/de_mse",
    "test/signflip_percentage",
    "test/singflip_percentage_de",
    "test/wass2_dist",
    "test/emd_dist",
    "test/sinkhorn_dist",
    "test/sliced_wasserstein_dist",
    "test/mmd",
    "ot_gene_pert/train_loss_final",
    "ot_gene_pert/val_loss_final",
}

HIGHER_IS_BETTER = {
    "test/avg_pvalue",
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_delta_pcc_de",
}

SELECTED_METRICS = [
    "test/mse",
    "test/de_mse",
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_delta_pcc_de",
    "test/signflip_percentage",
    "test/singflip_percentage_de",
    "test/emd_dist",
    "test/mmd",
]

AGGREGATE_METRICS = [
    "test/mse",
    "test/de_mse",
    "test/pseudo_bulked_pcc",
    "test/pseudo_bulked_pcc_de",
    "test/pseudo_bulked_delta_pcc",
    "test/pseudo_bulked_delta_pcc_de",
    "test/signflip_percentage",
    "test/singflip_percentage_de",
    "test/emd_dist",
    "test/sliced_wasserstein_dist",
    "test/mmd",
    "ot_gene_pert/val_loss_final",
]

FAILURE_SNIPPETS = {}


def parse_float(value: str) -> float:
    if value is None:
        return math.nan
    text = value.strip()
    if not text or text.lower() == "nan":
        return math.nan
    return float(text)


def metric_fieldnames():
    return [
        "test/mse",
        "test/de_mse",
        "test/avg_pvalue",
        "test/pseudo_bulked_pcc",
        "test/pseudo_bulked_pcc_de",
        "test/pseudo_bulked_delta_pcc",
        "test/pseudo_bulked_delta_pcc_de",
        "test/signflip_percentage",
        "test/singflip_percentage_de",
        "test/wass2_dist",
        "test/emd_dist",
        "test/sinkhorn_dist",
        "test/sliced_wasserstein_dist",
        "test/mmd",
        "ot_gene_pert/train_loss_final",
        "ot_gene_pert/val_loss_final",
    ]


def read_rows():
    merged = {}
    with BASE_SUMMARY_CSV.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            parsed = {
                "dataset": row["dataset"],
                "variant": row["variant"],
                "source_dir": row.get("source_dir", ""),
                "gpu_id": row.get("gpu_id", ""),
            }
            for key, value in row.items():
                if key in {"dataset", "variant", "source_dir", "gpu_id"}:
                    continue
                parsed[key] = parse_float(value)
            merged[(parsed["dataset"], parsed["variant"])] = parsed

    with NORMAN_BASELINE_METRICS.open() as handle:
        norman_metrics = json.load(handle)
    norman_row = {
        "dataset": "norman",
        "variant": "baseline",
        "source_dir": "norman_baseline_single_gene",
        "gpu_id": "",
    }
    for field in metric_fieldnames():
        norman_row[field] = parse_float(str(norman_metrics.get(field, "nan")))
    merged[(norman_row["dataset"], norman_row["variant"])] = norman_row
    return [merged[key] for key in sorted(merged)]


def build_index(rows):
    index = {}
    for row in rows:
        index.setdefault(row["dataset"], {})[row["variant"]] = row
    return index


def complete_dataset_names(index):
    return sorted(d for d, variants in index.items() if all(v in variants for v in VARIANT_ORDER))


def signed_improvement(metric: str, baseline: float, retrieval: float) -> float:
    if math.isnan(baseline) or math.isnan(retrieval):
        return math.nan
    if baseline == retrieval:
        return 0.0
    if metric in LOWER_IS_BETTER:
        return baseline - retrieval
    if metric in HIGHER_IS_BETTER:
        return retrieval - baseline
    raise KeyError(f"Unknown metric direction for {metric}")


def relative_improvement_percent(metric: str, baseline: float, retrieval: float) -> float:
    delta = signed_improvement(metric, baseline, retrieval)
    if math.isnan(delta):
        return math.nan
    denom = abs(baseline)
    if denom < 1e-12:
        if abs(retrieval) < 1e-12:
            return 0.0
        return math.nan
    return 100.0 * delta / denom


def mean_ignore_nan(values):
    filtered = [v for v in values if not math.isnan(v)]
    if not filtered:
        return math.nan
    return sum(filtered) / len(filtered)


def format_dataset_name(name: str) -> str:
    return name.replace("_essential", "").replace("_", "\n")


def write_merged_summary(rows):
    out_path = ROOT / "merged_fullset_summary.csv"
    fieldnames = ["dataset", "variant", "source_dir", "gpu_id"] + [
        k for k in rows[0].keys() if k not in {"dataset", "variant", "source_dir", "gpu_id"}
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_delta_csv(index, paired_datasets):
    out_path = ROOT / "metric_deltas.csv"
    fieldnames = [
        "dataset",
        "metric",
        "baseline",
        "retrieval",
        "signed_improvement",
        "relative_improvement_percent",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for dataset in paired_datasets:
            base = index[dataset]["baseline"]
            ret = index[dataset]["retrieval"]
            for metric in AGGREGATE_METRICS:
                writer.writerow(
                    {
                        "dataset": dataset,
                        "metric": metric,
                        "baseline": base.get(metric, math.nan),
                        "retrieval": ret.get(metric, math.nan),
                        "signed_improvement": signed_improvement(
                            metric, base.get(metric, math.nan), ret.get(metric, math.nan)
                        ),
                        "relative_improvement_percent": relative_improvement_percent(
                            metric, base.get(metric, math.nan), ret.get(metric, math.nan)
                        ),
                    }
                )


def plot_overview(index):
    datasets = sorted(index)
    metric_count = len(SELECTED_METRICS)
    cols = 2
    rows = math.ceil(metric_count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.9 * rows), squeeze=False)
    axes = axes.flatten()
    x = np.arange(len(datasets))
    width = 0.38

    for ax, metric in zip(axes, SELECTED_METRICS):
        baseline_vals = [index[d].get("baseline", {}).get(metric, math.nan) for d in datasets]
        retrieval_vals = [index[d].get("retrieval", {}).get(metric, math.nan) for d in datasets]
        ax.bar(x - width / 2, baseline_vals, width=width, color=VARIANT_COLORS["baseline"], label="Baseline")
        ax.bar(x + width / 2, retrieval_vals, width=width, color=VARIANT_COLORS["retrieval"], label="Retrieval Prior")
        ax.set_title(METRIC_LABELS[metric], fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([format_dataset_name(d) for d in datasets], fontsize=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        hint = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
        ax.text(0.98, 0.92, hint, transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#555")

        for idx, dataset in enumerate(datasets):
            if "baseline" not in index[dataset]:
                ax.text(idx - width / 2, ax.get_ylim()[1] * 0.03, "missing", rotation=90, fontsize=7, ha="center", va="bottom", color="#666")
            if "retrieval" not in index[dataset]:
                ax.text(idx + width / 2, ax.get_ylim()[1] * 0.03, "missing", rotation=90, fontsize=7, ha="center", va="bottom", color="#666")

    for ax in axes[metric_count:]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=2, frameon=False)
    fig.suptitle("Fullset OTGenePert vs Retrieval Prior", fontsize=16, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(ROOT / "benchmark_metric_overview.png", dpi=220)
    plt.close(fig)


def plot_heatmap(index, paired_datasets):
    heat_metrics = AGGREGATE_METRICS
    matrix = []
    for dataset in paired_datasets:
        base = index[dataset]["baseline"]
        ret = index[dataset]["retrieval"]
        matrix.append([relative_improvement_percent(metric, base[metric], ret[metric]) for metric in heat_metrics])

    arr = np.array(matrix, dtype=float)
    finite = arr[np.isfinite(arr)]
    limit = max(5.0, np.nanpercentile(np.abs(finite), 90)) if finite.size else 5.0

    fig, ax = plt.subplots(figsize=(14, max(3.5, 1.1 * len(paired_datasets) + 1.6)))
    masked = np.ma.masked_invalid(arr)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    im = ax.imshow(masked, aspect="auto", cmap="RdYlGn", norm=norm)
    ax.set_xticks(range(len(heat_metrics)))
    ax.set_xticklabels([METRIC_LABELS[m] for m in heat_metrics], rotation=45, ha="right")
    ax.set_yticks(range(len(paired_datasets)))
    ax.set_yticklabels([d.replace("_", " ") for d in paired_datasets])
    ax.set_title("Fullset Retrieval Relative Improvement vs Baseline (%)")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            value = arr[i, j]
            if math.isnan(value):
                ax.text(j, i, "NA", ha="center", va="center", fontsize=8, color="#444")
            else:
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7, color="#111")

    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("Signed relative improvement (%)")
    fig.tight_layout()
    fig.savefig(ROOT / "retrieval_relative_improvement_heatmap.png", dpi=220)
    plt.close(fig)


def plot_aggregate(index, paired_datasets):
    metrics = []
    means = []
    wins = []
    losses = []
    ties = []
    for metric in AGGREGATE_METRICS:
        values = []
        metric_wins = 0
        metric_losses = 0
        metric_ties = 0
        for dataset in paired_datasets:
            base = index[dataset]["baseline"][metric]
            ret = index[dataset]["retrieval"][metric]
            delta = signed_improvement(metric, base, ret)
            if math.isnan(delta):
                continue
            values.append(delta)
            if delta > 0:
                metric_wins += 1
            elif delta < 0:
                metric_losses += 1
            else:
                metric_ties += 1
        metrics.append(metric)
        means.append(mean_ignore_nan(values))
        wins.append(metric_wins)
        losses.append(metric_losses)
        ties.append(metric_ties)

    order = sorted(range(len(metrics)), key=lambda i: (float("-inf") if math.isnan(means[i]) else means[i]), reverse=True)
    metrics = [metrics[i] for i in order]
    means = [means[i] for i in order]
    wins = [wins[i] for i in order]
    losses = [losses[i] for i in order]
    ties = [ties[i] for i in order]

    y = np.arange(len(metrics))
    colors = ["#54A24B" if (not math.isnan(v) and v > 0) else "#E45756" if (not math.isnan(v) and v < 0) else "#BAB0AC" for v in means]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    finite_means = [abs(v) for v in means if not math.isnan(v)]
    offset = 0.01 * max(1.0, max(finite_means) if finite_means else 1.0)
    ax.barh(y, [0 if math.isnan(v) else v for v in means], color=colors)
    ax.axvline(0, color="#333", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([METRIC_LABELS[m] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlabel("Mean signed improvement over paired datasets")
    ax.set_title("Aggregate Fullset Retrieval Effect by Metric")
    ax.grid(axis="x", alpha=0.25)

    for yi, mean_value, w, l, t in zip(y, means, wins, losses, ties):
        label = "NA" if math.isnan(mean_value) else f"{mean_value:.4g}  ({w}W/{l}L/{t}T)"
        x = 0 if math.isnan(mean_value) else mean_value
        ax.text(x + (offset if x >= 0 else -offset), yi, label, va="center", ha="left" if x >= 0 else "right", fontsize=8)

    fig.tight_layout()
    fig.savefig(ROOT / "aggregate_metric_effects.png", dpi=220)
    plt.close(fig)


def plot_availability(index):
    datasets = sorted(index)
    matrix = []
    annotations = []
    for dataset in datasets:
        row = []
        ann_row = []
        for variant in VARIANT_ORDER:
            if variant in index[dataset]:
                row.append(1)
                ann_row.append("OK")
            elif (dataset, variant) in FAILURE_SNIPPETS:
                row.append(-1)
                ann_row.append("FAIL")
            else:
                row.append(0)
                ann_row.append("MISS")
        matrix.append(row)
        annotations.append(ann_row)

    arr = np.array(matrix)
    cmap = ListedColormap(["#E45756", "#D9D9D9", "#54A24B"])
    fig, ax = plt.subplots(figsize=(6.2, max(2.8, 0.9 * len(datasets) + 1.2)))
    ax.imshow(arr + 1, aspect="auto", cmap=cmap, vmin=0, vmax=2)
    ax.set_xticks(range(len(VARIANT_ORDER)))
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER])
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets)
    ax.set_title("Run Availability Across Fullset Benchmarks")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=9, color="#111")

    if ("norman", "baseline") in FAILURE_SNIPPETS:
        fig.text(0.01, 0.01, "norman baseline failed: evaluator supports only single-gene perturbations.", fontsize=8, ha="left")

    fig.tight_layout()
    fig.savefig(ROOT / "run_availability.png", dpi=220)
    plt.close(fig)


def write_readme(index, paired_datasets):
    lines = [
        "# Fullset Retrieval vs OTGenePert",
        "",
        "Generated from the existing merged fullset summary with the added Norman baseline row from:",
        "- `benchmark_runs/norman_baseline_single_gene/run_output/ot_gene_pert_metrics.json`",
        "",
        f"Datasets with both baseline and retrieval runs: {', '.join(paired_datasets)}.",
        "",
        "Files:",
        "- `benchmark_metric_overview.png`: raw per-dataset grouped bars for all available fullset runs.",
        "- `retrieval_relative_improvement_heatmap.png`: signed percent improvement for paired datasets only.",
        "- `aggregate_metric_effects.png`: average signed improvement per metric across paired datasets only.",
        "- `run_availability.png`: availability / failure status for baseline and retrieval runs.",
        "- `merged_fullset_summary.csv`: merged rows from both source benchmark summaries.",
        "- `metric_deltas.csv`: paired baseline/retrieval deltas for datasets with both runs.",
        "",
        "Notes:",
        "- `norman` baseline now comes from the standalone single-gene rerun and is included in paired comparisons.",
        "- Positive values in the heatmap and aggregate chart favor retrieval prior.",
    ]
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    index = build_index(rows)
    paired_datasets = complete_dataset_names(index)
    write_merged_summary(rows)
    write_delta_csv(index, paired_datasets)
    plot_overview(index)
    plot_heatmap(index, paired_datasets)
    plot_aggregate(index, paired_datasets)
    plot_availability(index)
    write_readme(index, paired_datasets)
    print(f"Wrote plots to {ROOT}")


if __name__ == "__main__":
    main()
