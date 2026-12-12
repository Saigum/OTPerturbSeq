from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path("/scratch/saigum/DistributedscNOT")
HOME_JOB_LAUNCH = Path("/home2/saigum/DistributedscNOT/job_launch")
OUT_DIR = REPO_ROOT / "reportvsot"
PLOTS_DIR = OUT_DIR / "plots"

DATASETS = [
    "adamson",
    "dixit",
    "norman",
    "replogle_k562_essential",
    "replogle_rpe1_essential",
]

DATASET_LABELS = {
    "adamson": "Adamson",
    "dixit": "Dixit",
    "norman": "Norman",
    "replogle_k562_essential": "Replogle K562 Essential",
    "replogle_rpe1_essential": "Replogle RPE1 Essential",
}

METRIC_PATTERNS = {
    "wass2": re.compile(r"^Avg Wasserstein-2 Distance:\s+([-+0-9.eE]+)"),
    "emd": re.compile(r"^Avg Exact EMD \(euclidean\):\s+([-+0-9.eE]+)"),
    "sinkhorn": re.compile(r"^Avg Sinkhorn OT:\s+([-+0-9.eE]+)"),
    "sliced_wass": re.compile(r"^Avg Sliced Wasserstein:\s+([-+0-9.eE]+)"),
    "mmd": re.compile(r"^Avg MMD:\s+([-+0-9.eE]+)"),
    "pb_mse": re.compile(r"^Average PseudoBulked MSE:\s+([-+0-9.eE]+)"),
    "pb_mse_de": re.compile(r"^Average PseudoBulked MSE on DE genes:\s+([-+0-9.eE]+)"),
    "sign_flip_pct": re.compile(r"^Average Sign Flip % \(All Genes\):\s+([-+0-9.eE]+)%"),
    "sign_flip_pct_de": re.compile(r"^Average Sign Flip % \(DE Genes\):\s+([-+0-9.eE]+)%"),
    "pcc": re.compile(r"^Avg PCC \(Mean-based / GEARS\):\s+([-+0-9.eE]+)"),
    "delta_pcc": re.compile(r"^Avg Delta PCC \(Mean-based / GEARS\):\s+([-+0-9.eE]+)"),
}

EPOCH_RE = re.compile(r"^Epoch\s+(\d+)\s+Val MSE:\s+([-+0-9.eE]+)")

COMPETITOR = {
    "adamson": {
        "model": "ModelFlexibleEmbs",
        "pert_r2": 0.39062249660491943,
        "pert_mse": 0.03307518787268135,
        "pert_emd": 14.68469581402939,
        "pert_r2_de": 0.8833197355270386,
        "pert_mse_de": 0.11519877188321617,
        "pert_emd_de": 1.7050104815487055,
    },
    "norman": {
        "model": "ModelFlexibleEmbs",
        "pert_r2": 0.39130014181137085,
        "pert_mse": 0.01731217607311061,
        "pert_emd": 9.547593822495802,
        "pert_r2_de": 0.6239489912986755,
        "pert_mse_de": 0.5742330831950003,
        "pert_emd_de": 3.421491567661037,
    },
}

FAMILY_DESCRIPTIONS = {
    "baseline": "FullAttnetionPertEmb: default full-attention transport model with perturbation embeddings.",
    "no_potential": "pcnet: PCNet no-potential runs.",
    "moe_no_potential": "Mixture-of-experts decoder without potential loss.",
    "pathway_moe": "MoE runs with pathway supervision and routing/prior iterations.",
    "pathway_moe_main3": "Pathway MoE with `main3.py` hybrid distribution loss.",
    "cv5_unseen_perturbation": "Five-fold unseen-perturbation cross-validation runs for the PCNet configuration family.",
}

DISPLAY_FAMILY = {
    "baseline": "FullAttnetionPertEmb",
    "no_potential": "pcnet",
    "moe_no_potential": "moe_no_potential",
    "pathway_moe": "pathway_moe",
    "pathway_moe_main3": "pathway_moe_main3",
    "cv5_unseen_perturbation": "pcnet_cv5",
}

LOWER_IS_BETTER = {"wass2", "emd", "pb_mse", "pb_mse_de", "mmd", "sinkhorn", "sliced_wass"}
HIGHER_IS_BETTER = {"pcc", "delta_pcc", "pcc_sq"}


def detect_dataset(name: str) -> str | None:
    for dataset in sorted(DATASETS, key=len, reverse=True):
        if name.startswith(dataset):
            return dataset
    return None


def classify_family(rel_path: str) -> str:
    filename = Path(rel_path).name
    if "cv5" in rel_path or "cv5" in filename:
        return "cv5_unseen_perturbation"
    if "main3" in rel_path or "main3" in filename:
        return "pathway_moe_main3"
    if rel_path.startswith("moe_pathway_logs"):
        return "pathway_moe"
    if rel_path.startswith("moe_logs"):
        return "moe_no_potential"
    if "_moe_no_potential_" in filename:
        return "moe_no_potential"
    if "_no_potential_" in filename:
        return "no_potential"
    return "baseline"


def parse_log(log_path: Path) -> dict | None:
    dataset = detect_dataset(log_path.name)
    if dataset is None:
        return None

    rel_path = str(log_path.relative_to(HOME_JOB_LAUNCH))
    family = classify_family(rel_path)
    text = log_path.read_text(errors="ignore").splitlines()

    val_records = []
    test_record = None
    current_phase = None
    current_metrics = {}

    def finalize_current(epoch: int | None = None) -> None:
        nonlocal current_phase, current_metrics, test_record
        if not current_phase or not current_metrics:
            current_phase = None
            current_metrics = {}
            return
        record = dict(current_metrics)
        record["phase"] = current_phase
        if epoch is not None:
            record["epoch"] = epoch
        if current_phase == "val":
            val_records.append(record)
        elif current_phase == "test":
            test_record = record
        current_phase = None
        current_metrics = {}

    for line in text:
        line = line.strip()
        if line.startswith("Testing Validation"):
            finalize_current()
            current_phase = "val"
            current_metrics = {}
            continue
        if line.startswith("Performing fillup on test phase"):
            finalize_current()
            current_phase = "test"
            current_metrics = {}
            continue
        if line.startswith("Running TestLoop"):
            finalize_current()
            continue

        matched_metric = False
        for key, pattern in METRIC_PATTERNS.items():
            match = pattern.match(line)
            if match:
                current_metrics[key] = float(match.group(1))
                matched_metric = True
                break
        if matched_metric:
            continue

        epoch_match = EPOCH_RE.match(line)
        if epoch_match:
            epoch = int(epoch_match.group(1))
            finalize_current(epoch=epoch)
            continue

        if line == "Done.":
            finalize_current()

    finalize_current()

    nonzero_test = None
    if test_record:
        core_metrics = [test_record.get("wass2"), test_record.get("pb_mse"), test_record.get("pcc")]
        if any(value is not None and abs(value) > 1e-12 for value in core_metrics):
            nonzero_test = test_record

    best_val = None
    if val_records:
        best_val = min(val_records, key=lambda x: (x.get("pb_mse", math.inf), x.get("wass2", math.inf)))

    selected = None
    selected_phase = None
    if nonzero_test is not None:
        selected = nonzero_test
        selected_phase = "test"
    elif best_val is not None:
        selected = best_val
        selected_phase = "val_best_pb_mse"

    if selected is None:
        return {
            "dataset": dataset,
            "family": family,
            "rel_path": rel_path,
            "status": "no_metrics",
            "val_records": 0,
        }

    output = {
        "dataset": dataset,
        "family": family,
        "rel_path": rel_path,
        "status": "ok",
        "selected_phase": selected_phase,
        "num_val_records": len(val_records),
        "has_nonzero_test": nonzero_test is not None,
        "best_val_epoch": best_val.get("epoch") if best_val else None,
    }
    output.update(selected)
    if "pcc" in output and output["pcc"] is not None:
        output["pcc_sq"] = output["pcc"] ** 2
    return output


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def load_runs() -> list[dict]:
    runs = []
    for log_path in sorted(HOME_JOB_LAUNCH.glob("*/*.out")):
        parsed = parse_log(log_path)
        if parsed:
            runs.append(parsed)
    return runs


def aggregate_family_best(runs: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for run in runs:
        if run.get("status") != "ok":
            continue
        grouped[(run["dataset"], run["family"])].append(run)

    rows = []
    for (dataset, family), items in sorted(grouped.items()):
        row = {
            "dataset": dataset,
            "family": family,
            "n_runs": len(items),
            "phases": Counter(item["selected_phase"] for item in items),
        }
        for metric in ["wass2", "emd", "pb_mse", "pb_mse_de", "pcc", "pcc_sq", "delta_pcc", "mmd"]:
            values = [(item.get(metric), item["rel_path"]) for item in items if item.get(metric) is not None]
            if not values:
                row[f"best_{metric}"] = None
                row[f"best_{metric}_run"] = None
                continue
            if metric in LOWER_IS_BETTER:
                best_value, best_run = min(values, key=lambda x: x[0])
            else:
                best_value, best_run = max(values, key=lambda x: x[0])
            row[f"best_{metric}"] = best_value
            row[f"best_{metric}_run"] = best_run
        rows.append(row)
    return rows


def inventory_experiments(runs: list[dict]) -> dict:
    inventory = defaultdict(lambda: defaultdict(list))
    for run in runs:
        inventory[run["family"]][run["dataset"]].append(run["rel_path"])
    return {
        family: {
            dataset: sorted(paths)
            for dataset, paths in sorted(dataset_map.items())
        }
        for family, dataset_map in sorted(inventory.items())
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in fieldnames:
                value = row.get(key)
                if isinstance(value, Counter):
                    value = json.dumps(dict(value), sort_keys=True)
                out[key] = value
            writer.writerow(out)


def plot_family_metric_grid(summary_rows: list[dict]) -> None:
    families = ["baseline", "no_potential", "moe_no_potential", "pathway_moe", "pathway_moe_main3"]
    metrics = [
        ("best_wass2", "Wasserstein-2", True),
        ("best_emd", "Exact EMD", True),
        ("best_pb_mse", "PseudoBulk MSE", True),
        ("best_pb_mse_de", "PseudoBulk MSE (DE)", True),
        ("best_pcc", "PCC", False),
        ("best_delta_pcc", "Delta PCC", False),
    ]
    colors = {
        "baseline": "#4c78a8",
        "no_potential": "#f58518",
        "moe_no_potential": "#54a24b",
        "pathway_moe": "#e45756",
        "pathway_moe_main3": "#72b7b2",
    }

    index = {(row["dataset"], row["family"]): row for row in summary_rows}
    fig, axes = plt.subplots(len(DATASETS), len(metrics), figsize=(24, 18), constrained_layout=True)
    for i, dataset in enumerate(DATASETS):
        for j, (metric_key, title, lower_better) in enumerate(metrics):
            ax = axes[i, j]
            values = []
            labels = []
            bar_colors = []
            for family in families:
                row = index.get((dataset, family))
                if not row:
                    continue
                value = row.get(metric_key)
                if value is None:
                    continue
                values.append(value)
                labels.append(DISPLAY_FAMILY[family].replace("_", "\n"))
                bar_colors.append(colors[family])
            if values:
                ax.bar(range(len(values)), values, color=bar_colors)
                ax.set_xticks(range(len(values)))
                ax.set_xticklabels(labels, rotation=0, fontsize=8)
                best = min(values) if lower_better else max(values)
                for k, value in enumerate(values):
                    weight = "bold" if value == best else "normal"
                    ax.text(k, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7, fontweight=weight)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(DATASET_LABELS[dataset])
    fig.suptitle("Best Available Metric by Dataset and Experiment Family", fontsize=18)
    fig.savefig(PLOTS_DIR / "family_metric_grid.png", dpi=200)
    plt.close(fig)


def plot_competitor_comparison(summary_rows: list[dict]) -> None:
    families = ["baseline", "no_potential", "moe_no_potential", "pathway_moe", "pathway_moe_main3"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]
    metric_specs = [
        ("best_pcc_sq", "Approx R2 (PCC^2)", "pert_r2"),
        ("best_pb_mse", "PseudoBulk MSE", "pert_mse"),
        ("best_emd", "Exact EMD", "pert_emd"),
        ("best_pb_mse_de", "PseudoBulk MSE (DE)", "pert_mse_de"),
    ]
    index = {(row["dataset"], row["family"]): row for row in summary_rows}

    fig, axes = plt.subplots(2, len(metric_specs), figsize=(20, 10), constrained_layout=True)
    for i, dataset in enumerate(["adamson", "norman"]):
        comp = COMPETITOR[dataset]
        for j, (metric_key, title, comp_key) in enumerate(metric_specs):
            ax = axes[i, j]
            values = []
            labels = []
            metric_base_key = metric_key.replace("best_", "")
            for family in families:
                row = index.get((dataset, family))
                if not row:
                    continue
                value = row.get(metric_key)
                if value is None:
                    continue
                values.append(value)
                labels.append(DISPLAY_FAMILY[family].replace("_", "\n"))
            x = np.arange(len(values))
            if len(values):
                ax.bar(x, values, color=colors[: len(values)])
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=8)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
            comp_value = comp[comp_key]
            ax.axhline(comp_value, color="black", linestyle="--", linewidth=1.5, label="Competitor")
            ax.set_title(f"{DATASET_LABELS[dataset]}: {title}")
            if j == 0:
                ax.set_ylabel("Value")
            ax.legend(loc="best", fontsize=8)
    fig.suptitle("Our Experiment Families vs Competitor Benchmarks", fontsize=18)
    fig.savefig(PLOTS_DIR / "competitor_comparison.png", dpi=200)
    plt.close(fig)


def plot_run_coverage(runs: list[dict]) -> None:
    family_order = ["baseline", "no_potential", "moe_no_potential", "pathway_moe", "pathway_moe_main3", "cv5_unseen_perturbation"]
    phase_colors = {"test": "#54a24b", "val_best_pb_mse": "#e45756"}
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    axes = axes.ravel()
    for idx, family in enumerate(family_order):
        ax = axes[idx]
        counts = defaultdict(Counter)
        for run in runs:
            if run.get("family") == family and run.get("status") == "ok":
                counts[run["dataset"]][run["selected_phase"]] += 1
        datasets = DATASETS
        bottom = np.zeros(len(datasets))
        for phase in ["test", "val_best_pb_mse"]:
            vals = np.array([counts[d][phase] for d in datasets])
            ax.bar(np.arange(len(datasets)), vals, bottom=bottom, label=phase, color=phase_colors[phase])
            bottom += vals
        ax.set_title(DISPLAY_FAMILY[family].replace("_", " "))
        ax.set_xticks(np.arange(len(datasets)))
        ax.set_xticklabels([DATASET_LABELS[d].replace(" ", "\n") for d in datasets], fontsize=8)
        ax.set_ylabel("Run count")
        ax.legend(fontsize=8)
    fig.suptitle("How Many Runs Contributed Test vs Validation Metrics", fontsize=18)
    fig.savefig(PLOTS_DIR / "run_phase_coverage.png", dpi=200)
    plt.close(fig)


def build_readme(runs: list[dict], summary_rows: list[dict], inventory: dict) -> str:
    total_ok = sum(1 for run in runs if run.get("status") == "ok")
    total_all = len(runs)
    family_counts = Counter(run["family"] for run in runs)
    ok_family_counts = Counter(run["family"] for run in runs if run.get("status") == "ok")
    summary_index = {(row["dataset"], row["family"]): row for row in summary_rows}

    lines = []
    lines.append("# Report Vs OT")
    lines.append("")
    lines.append("This report compares the logged results of our runs against the competitor numbers provided for Adamson and Norman. When a run had nonzero `test` metrics, those were used. Otherwise, the best validation snapshot by lowest pseudobulk MSE was used.")
    lines.append("")
    lines.append("## Experiments Tried")
    lines.append("")
    for family in ["baseline", "no_potential", "moe_no_potential", "pathway_moe", "pathway_moe_main3", "cv5_unseen_perturbation"]:
        lines.append(f"- `{DISPLAY_FAMILY[family]}`: {FAMILY_DESCRIPTIONS[family]}")
        lines.append(f"  Logged runs found: `{family_counts.get(family, 0)}` total, `{ok_family_counts.get(family, 0)}` with usable metrics.")
    lines.append("")
    lines.append("## Notes On Metric Mapping")
    lines.append("")
    lines.append("- Competitor `pert_mse` is compared to our `Average PseudoBulked MSE`.")
    lines.append("- Competitor `pert_emd` is compared to our `Avg Exact EMD (euclidean)`; our logs also include Wasserstein-2 separately.")
    lines.append("- Competitor `pert_r2` does not have a direct logged equivalent here. I report both our `PCC` and an approximate `PCC^2` view in the plots, but that is only a rough comparison.")
    lines.append("- We do have a logged DE-gene MSE (`Average PseudoBulked MSE on DE genes`), but we do not have direct logged DE-only R2/PCC or DE-only EMD equivalents in these logs.")
    lines.append("")
    lines.append("## Coverage")
    lines.append("")
    lines.append(f"- Parsed `.out` logs: `{total_all}`")
    lines.append(f"- Runs with usable metrics: `{total_ok}`")
    lines.append(f"- Output plots: [plots/family_metric_grid.png](plots/family_metric_grid.png), [plots/competitor_comparison.png](plots/competitor_comparison.png), [plots/run_phase_coverage.png](plots/run_phase_coverage.png)")
    lines.append("")
    lines.append("## Best Available Family-Level Results")
    lines.append("")
    lines.append("| Dataset | Family | Runs | Best W2 | Best EMD | Best MSE | Best DE MSE | Best PCC | Best Delta PCC |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dataset in DATASETS:
        for family in ["baseline", "no_potential", "moe_no_potential", "pathway_moe", "pathway_moe_main3"]:
            row = summary_index.get((dataset, family))
            if not row:
                continue
            lines.append(
                f"| {DATASET_LABELS[dataset]} | `{DISPLAY_FAMILY[family]}` | {row['n_runs']} | {fmt(row.get('best_wass2'))} | {fmt(row.get('best_emd'))} | {fmt(row.get('best_pb_mse'))} | {fmt(row.get('best_pb_mse_de'))} | {fmt(row.get('best_pcc'))} | {fmt(row.get('best_delta_pcc'))} |"
            )
    lines.append("")
    lines.append("## Competitor-Focused Comparison")
    lines.append("")
    for dataset in ["adamson", "norman"]:
        lines.append(f"### {DATASET_LABELS[dataset]}")
        lines.append("")
        comp = COMPETITOR[dataset]
        lines.append(f"- Competitor model: `{comp['model']}`")
        lines.append(f"- Competitor `pert_r2`: `{comp['pert_r2']:.4f}`")
        lines.append(f"- Competitor `pert_mse`: `{comp['pert_mse']:.4f}`")
        lines.append(f"- Competitor `pert_emd`: `{comp['pert_emd']:.4f}`")
        lines.append(f"- Competitor `pert_mse_de`: `{comp['pert_mse_de']:.4f}`")
        best_mse_rows = [row for row in summary_rows if row["dataset"] == dataset and row["family"] != "cv5_unseen_perturbation" and row.get("best_pb_mse") is not None]
        if best_mse_rows:
            best_mse_row = min(best_mse_rows, key=lambda x: x["best_pb_mse"])
            best_emd_row = min([row for row in best_mse_rows if row.get("best_emd") is not None], key=lambda x: x["best_emd"])
            best_pcc_row = max([row for row in best_mse_rows if row.get("best_pcc") is not None], key=lambda x: x["best_pcc"])
            lines.append(f"- Best of our families by MSE: `{DISPLAY_FAMILY[best_mse_row['family']]}` with `{best_mse_row['best_pb_mse']:.4f}`")
            lines.append(f"- Best of our families by EMD: `{DISPLAY_FAMILY[best_emd_row['family']]}` with `{best_emd_row['best_emd']:.4f}`")
            lines.append(f"- Best of our families by PCC: `{DISPLAY_FAMILY[best_pcc_row['family']]}` with `{best_pcc_row['best_pcc']:.4f}`")
        lines.append("")
    lines.append("## Raw Experiment Inventory")
    lines.append("")
    for family, dataset_map in inventory.items():
        lines.append(f"### `{DISPLAY_FAMILY[family]}`")
        lines.append("")
        for dataset, paths in dataset_map.items():
            lines.append(f"- `{DATASET_LABELS.get(dataset, dataset)}`: `{len(paths)}` logs")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)

    runs = load_runs()
    summary_rows = aggregate_family_best(runs)
    inventory = inventory_experiments(runs)

    write_csv(
        OUT_DIR / "run_metrics.csv",
        runs,
        [
            "dataset",
            "family",
            "rel_path",
            "status",
            "selected_phase",
            "num_val_records",
            "has_nonzero_test",
            "best_val_epoch",
            "epoch",
            "wass2",
            "emd",
            "sinkhorn",
            "sliced_wass",
            "mmd",
            "pb_mse",
            "pb_mse_de",
            "sign_flip_pct",
            "sign_flip_pct_de",
            "pcc",
            "pcc_sq",
            "delta_pcc",
        ],
    )

    write_csv(
        OUT_DIR / "family_metric_summary.csv",
        summary_rows,
        [
            "dataset",
            "family",
            "n_runs",
            "phases",
            "best_wass2",
            "best_wass2_run",
            "best_emd",
            "best_emd_run",
            "best_pb_mse",
            "best_pb_mse_run",
            "best_pb_mse_de",
            "best_pb_mse_de_run",
            "best_pcc",
            "best_pcc_run",
            "best_pcc_sq",
            "best_pcc_sq_run",
            "best_delta_pcc",
            "best_delta_pcc_run",
            "best_mmd",
            "best_mmd_run",
        ],
    )

    (OUT_DIR / "experiment_inventory.json").write_text(json.dumps(inventory, indent=2))
    plot_family_metric_grid(summary_rows)
    plot_competitor_comparison(summary_rows)
    plot_run_coverage(runs)
    (OUT_DIR / "README.md").write_text(build_readme(runs, summary_rows, inventory))


if __name__ == "__main__":
    main()
