# Results index

Experiment-level dataset/model/split/seed/fold, metric-key, test-vs-validation and held-out-status metadata are in [`experiment_index.csv`](experiment_index.csv). Source locations, file hashes, storage paths, duplicate aliases and classifications are in `../provenance/results_manifest.json`. Reviewed exclusions are in `../provenance/exclusions_review.json`. ZIP central directory inventory is in `../provenance/archive_inventory.csv`; member hashes and in-archive destinations for copied ZIPs are in `../provenance/archive_member_inventory.csv`.

## Four potential variants

The table below copies the logger’s terminal values. They are four variants, not four repeats or fold means. The source uses `test/*` labels, but dataset and split are absent, so held-out status is unresolved. Validation W2 is distinct. No metric was recomputed.

| Variant | Test PCC (step 306) | Test delta-PCC (step 306) | Test W2 (step 306) | Validation W2 (step 305) |
|---|---:|---:|---:|---:|
| Pseudo_Bulk_MSE_Potential_2 | 0.9781694412231445 | 0.6954695201582379 | 24.585057872347164 | 24.4466780446723 |
| Pseudobulk_MSE_potential | 0.9796683192253113 | 0.6672388464212418 | 24.617959741861043 | 24.63049961166875 |
| PseudoBulkMSEPotential | 0.36425986886024475 | 0.02517054120407385 | 44.149767502808515 | 44.33579083977044 |
| PseudoBulkMSENoPotential | 0.9833020567893982 | 0.6900086683385512 | 23.78051834455984 | 23.446387083311272 |

The poor `PseudoBulkMSEPotential` variant remains included. PCC² was not derived or used as R².

## Representative figures

- [Historical no-potential vs OT comparison](../figures/no_potential_vs_ot_equivalent.png)
- [Historical OT family metric grid](../figures/family_metric_grid.png)
- [OTGenePert vs retrieval benchmark overview](../figures/otgenepert_vs_retrieval_v3_metric_overview.png)
- [GEARS/TxPert comparison](../snapshots/txpert_retrieval_gears_otgenepert/plots/)
- [OTGenePert PCNet per-perturbation figures](../figures/pcnet_edge_benchmark/ot-gene-pert_results/)

## Author and model labels

`direct_neural_ot_result` denotes the foundation/transport/potential runs and raw logs. `project_ot_extension_result` denotes OTGenePert objective ablations. `upstream_baseline_result` denotes upstream OTGenePert baseline outputs and weights; these scores are not attributed to the project’s transport/potential model. `comparison_context` and `historical_report` contain mixed or archival evidence.

## Artifact index

| Class | Artifact | Contents | Scope notes |
|---|---|---|---|
| direct_neural_ot_result | `results/potential_ablation_metrics.csv` | Four named potential/no-potential variants extracted directly from logger files. | test-labelled snapshot at step 306; held-out status, dataset, split, folds and seeds are unknown. |
| project_ot_extension_result | `results/fullset_ablation_summary.csv` | Five OTGenePert objective variants (full plus no_de/no_recon/no_mean/no_aux). | source labels metrics test/* and records train/validation losses separately; dataset/split details are unresolved in this summary. |
| project_ot_extension_result | `results/hvg_subset_ablation_summary.csv` | HVG-subset OTGenePert objective ablation summary. | source fields retained |
| direct_neural_ot_result | `results/legacy_potential_log.csv` | Validation W2 training history for the four potential variants. | validation only; last recorded step 305 |
| direct_neural_ot_result | `results/legacy_pcc_log.csv` | Test PCC logger values for four potential variants. | test-labelled snapshot; step 306; no split proof |
| direct_neural_ot_result | `results/legacy_delta_pcc_log.csv` | Test delta-PCC logger values for four potential variants. | test-labelled snapshot; step 306; no split proof |
| direct_neural_ot_result | `results/legacy_test_wass2_log.csv` | Test W2 logger values for four potential variants. | test-labelled snapshot; step 306; no split proof |
| upstream_baseline_result | `results/logs_otgenepert.csv` | Additional OTGenePert logger output. | raw log preserved |
| upstream_baseline_result | `results/OTGenePert_comparator_metrics.csv` | Isolated OTGenePert comparator CSV from mixed model comparison analysis. | comparison provenance |
| upstream_baseline_result | `snapshots/norman_multigene_otgenepert/` | OTGenePert Norman run checkpoints, metrics, splits, generated configs and task logs. | source path explicitly identifies OTGenePert family |
| upstream_baseline_result | `snapshots/norman_baseline_single_gene/` | Norman single-gene OTGenePert baseline metrics, split, config, log and checkpoint. | source path explicitly identifies OTGenePert baseline |
| upstream_baseline_result | `figures/pcnet_edge_benchmark/ot-gene-pert_results/` | OTGenePert per-perturbation PCNet edge figures. | figure artifacts preserved |
| comparison_context | `reports/reportvsot/` | Historical 94-log report tables, plots, source and inventory. | may use validation fallback; PCC² is a rough comparison only, not R²; raw .out logs absent |
| comparison_context | `snapshots/benchmark_runs_otgenepert_vs_retrieval*` | Versioned OTGenePert vs retrieval benchmark bundles with configs, splits, baseline artifacts, tables and plots. | mixed comparator context; retrieval checkpoint weights omitted from unpacked runs |
| comparison_context | `snapshots/retrieval_gears_otgenepert/` | OTGenePert/retrieval/GEARS comparison tables and plots. | mixed comparison context |
| comparison_context | `snapshots/collected_otgenepert_retrieval_reports/` | Collected OTGenePert/retrieval metric tables and plots. | mixed comparison context |
| comparison_context | `snapshots/txpert_retrieval_gears_otgenepert/` | OTGenePert/retrieval/GEARS/TxPert comparison metrics and plots. | mixed comparison context |
| comparison_context | `snapshots/nfset_replogle_grouped_results/` | Versioned Replogle grouped OTGenePert/retrieval/GEARS tables and plots. | mixed comparison context |
| comparison_context | `snapshots/benchmark_metrics/` | Per-dataset benchmark metric snapshots. | model labels preserved in source files |
| comparison_context | `snapshots/single_gene/` | Single-gene benchmark results, splits, checkpoints, logs and plots. | comparison context |
| comparison_context | `provenance/archive_member_inventory.csv` | Matched OT/potential members from copied ZIPs, with member SHA-256 and in-archive stored path. | member data remain inside intact copied archives |
| historical_report | `reports/legacy_report/` | Historical thesis/report PDFs and source artifacts. | archival claims, not new evaluation |
