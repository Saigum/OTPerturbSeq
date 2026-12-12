#!/usr/bin/env python3
"""Merge recalculated TxPert pseudo-bulk metrics into the grouped report."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


REPORT_ROOT = Path(__file__).resolve().parent
# This report is nested below scratch/saigum/DistributedscNOT; the recalculated
# TxPert metrics are stored at the workspace root.
TXPERT_FOLDS = REPORT_ROOT.parents[4] / "txpert_metrics" / "fold_summaries.csv"


def read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), str(row["model"]))].append(row)

    summaries: list[dict[str, Any]] = []
    excluded = {"dataset", "model", "fold", "metrics_path"}
    for (dataset, model), group in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "num_completed_folds": len(group),
        }
        keys = list(dict.fromkeys(key for row in group for key in row if key not in excluded))
        for key in keys:
            numbers = [number for row in group if (number := as_number(row.get(key))) is not None]
            if numbers:
                mean = sum(numbers) / len(numbers)
                summary[f"{key}_mean"] = mean
                summary[f"{key}_std"] = math.sqrt(sum((number - mean) ** 2 for number in numbers) / len(numbers))
            else:
                text = [str(row[key]) for row in group if row.get(key) not in (None, "")]
                if text:
                    summary[key] = ",".join(sorted(set(text)))
        summaries.append(summary)
    return summaries


def main() -> None:
    report_rows = read_csv(REPORT_ROOT / "fold_metrics.csv")
    txpert_metrics = {
        (row["dataset"], int(row["fold"])): row
        for row in read_csv(TXPERT_FOLDS)
    }
    updated = 0
    for row in report_rows:
        if row["model"] != "txpert_native":
            continue
        metric = txpert_metrics.get((row["dataset"], int(row["fold"])))
        if metric is None:
            continue
        # Directly comparable metrics from the recalculated TxPert predictions.
        row["test/pseudo_bulked_delta_pcc"] = metric["pseudobulk_delta_pearson_all_mean"]
        row["test/pseudo_bulked_delta_pcc_de"] = metric["pseudobulk_delta_pearson_de_mean"]
        row["test/wass2_dist"] = metric["w2_all_mean"]
        # Preserve the DE transport result using an explicit TxPert-specific name.
        row["txpert/w2_de_mean"] = metric["w2_de_mean"]
        row["metric_schema"] = "txpert_recalculated_pseudobulk"
        updated += 1

    summaries = aggregate(report_rows)
    write_csv(REPORT_ROOT / "fold_metrics.csv", report_rows)
    (REPORT_ROOT / "fold_metrics.json").write_text(json.dumps(report_rows, indent=2) + "\n")
    write_csv(REPORT_ROOT / "summary_metrics.csv", summaries)
    (REPORT_ROOT / "summary_metrics.json").write_text(json.dumps(summaries, indent=2) + "\n")
    audit = {
        "source": str(TXPERT_FOLDS),
        "updated_txpert_fold_rows": updated,
        "mapped_metrics": {
            "pseudobulk_delta_pearson_all_mean": "test/pseudo_bulked_delta_pcc",
            "pseudobulk_delta_pearson_de_mean": "test/pseudo_bulked_delta_pcc_de",
            "w2_all_mean": "test/wass2_dist",
            "w2_de_mean": "txpert/w2_de_mean",
        },
    }
    (REPORT_ROOT / "txpert_metrics_merge_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
