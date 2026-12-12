# README checks

## Reported metrics and plots

The four README rows use the variant names and decimal strings in `results/potential_ablation_metrics.csv`. The original `test/pseudo_bulked_pcc`, `test/pseudo_bulked_delta_pcc` and `test/wass2_distance` keys are at step 306. The final `val/wass2_dist` values are at step 305. Neither the logger keys nor the labels in the report identify the dataset, split, seed or fold. [PCC](../results/legacy_pcc_log.csv) · [Delta-PCC](../results/legacy_delta_pcc_log.csv) · [Test W2](../results/legacy_test_wass2_log.csv) · [Validation W2](../results/legacy_potential_log.csv)

Both embedded PNGs were inspected and their paths matched `stored_as` in the results manifest. `VariantMetrics.png` omits `PseudoBulkMSEPotential`. The `reportvsot` grid uses best available results, with lowest pseudobulk MSE validation snapshots where test results were unavailable. The main historical comparison also shows PCC² next to competitor R², and the separate equivalent comparison derives a PCC-like value from sqrt(R²). The README uses the raw logger PCC and avoids either conversion. [Results manifest](results_manifest.json) · [Plot methodology](../reports/reportvsot/README.md) · [Historical equivalent comparison](../reports/reportvsot/equivalent_no_potential_vs_ot.md)

## OTGenePert baseline split check

For the five v3 datasets, the parsed `<dataset>/runs/baseline_otgenepert/split.json` equals the parsed `<dataset>/split.json`. In each file the pairwise intersections of `train_conds`, `val_conds` and `test_conds` consist only of `ctrl`. The generated baseline YAML files record seed 0 and point to the dataset's split JSON. The test condition counts below exclude `ctrl`. [Archived v3 baseline runs](../snapshots/otgenepert_vs_retrieval_v3/)

| Dataset | Non-control test conditions | Source test PCC | Split and metric artifacts |
| --- | ---: | ---: | --- |
| Adamson | 18 | 0.9789839088916779 | [Split](../snapshots/otgenepert_vs_retrieval_v3/adamson/split.json) · [Metrics](../snapshots/otgenepert_vs_retrieval_v3/adamson/runs/baseline_otgenepert/ot_gene_pert_metrics.json) |
| Dixit | 4 | 0.0 | [Split](../snapshots/otgenepert_vs_retrieval_v3/dixit/split.json) · [Metrics](../snapshots/otgenepert_vs_retrieval_v3/dixit/runs/baseline_otgenepert/ot_gene_pert_metrics.json) |
| Norman | 31 | 0.9930918117364248 | [Split](../snapshots/otgenepert_vs_retrieval_v3/norman/split.json) · [Metrics](../snapshots/otgenepert_vs_retrieval_v3/norman/runs/baseline_otgenepert/ot_gene_pert_metrics.json) |
| Replogle K562 Essential | 219 | 0.9876991794222877 | [Split](../snapshots/otgenepert_vs_retrieval_v3/replogle_k562_essential/split.json) · [Metrics](../snapshots/otgenepert_vs_retrieval_v3/replogle_k562_essential/runs/baseline_otgenepert/ot_gene_pert_metrics.json) |
| Replogle RPE1 Essential | 309 | 0.9731348334132014 | [Split](../snapshots/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/split.json) · [Metrics](../snapshots/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/runs/baseline_otgenepert/ot_gene_pert_metrics.json) |

The Dixit metric file has zeros for its test fields except `test/avg_pvalue`, which is `NaN`. Treat those values as unusable for comparison. This check used saved metrics and split metadata. It did not rerun evaluation, audit cell-level leakage or establish a common split with the neural OT ablation. [Experiment index](../results/experiment_index.csv)

## Commands and prose

Checked the documented interface against the package entry points, configuration files, input loader, checkpoint writer and prediction command. The archived source was read for attribution and model scope without being imported. The Adamson metadata confirms the expression dimensions, the AIDO representation, and the absence of `obs.split`. [Package metadata](../pyproject.toml) · [Trainer](../runnable/otperturbseq/train.py) · [Evaluator](../runnable/otperturbseq/evaluate.py) · [Adamson metadata](adamson_input_metadata.json)

Applied the humanizer skill in embedded mode and reread the README against the preserved results and current interface. The edit removed redundant setup and summaries while preserving metric labels, decimal strings and figure scope. All 53 README links and 23 links in these notes resolved. An independent CSV check matched all 16 README values to their original logger fields and steps. The portable trainer’s `--check-config` and evaluator help both ran successfully.
