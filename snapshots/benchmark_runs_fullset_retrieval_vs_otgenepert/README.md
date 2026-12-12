# Fullset Retrieval vs OTGenePert

Generated from the existing merged fullset summary with the added Norman baseline row from:
- `benchmark_runs/norman_baseline_single_gene/run_output/ot_gene_pert_metrics.json`

Datasets with both baseline and retrieval runs: adamson, dixit, norman.

Files:
- `benchmark_metric_overview.png`: raw per-dataset grouped bars for all available fullset runs.
- `retrieval_relative_improvement_heatmap.png`: signed percent improvement for paired datasets only.
- `aggregate_metric_effects.png`: average signed improvement per metric across paired datasets only.
- `run_availability.png`: availability / failure status for baseline and retrieval runs.
- `merged_fullset_summary.csv`: merged rows from both source benchmark summaries.
- `metric_deltas.csv`: paired baseline/retrieval deltas for datasets with both runs.

Notes:
- `norman` baseline now comes from the standalone single-gene rerun and is included in paired comparisons.
- Positive values in the heatmap and aggregate chart favor retrieval prior.
