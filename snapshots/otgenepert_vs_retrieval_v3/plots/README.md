# Benchmark Plots

Generated from `benchmark_runs/otgenepert_vs_retrieval_v3/summary.csv` across 4 datasets.

Excluded datasets:
- `adamson`: omitted because it is an HVG-vs-fullset comparison rather than part of the aligned HVG-subset benchmark.

Files:
- `benchmark_metric_overview.png`: per-dataset grouped bars for the main evaluation metrics.
- `retrieval_relative_improvement_heatmap.png`: signed percent improvement of retrieval over baseline.
- `aggregate_metric_effects.png`: average signed improvement per metric with win/loss counts.
- `metric_deltas.csv`: raw baseline/retrieval values and computed deltas for 12 metrics.

Interpretation:
- Positive values in the heatmap and aggregate chart favor retrieval prior.
- Negative values favor the baseline OTGenePert run.
- `NA` indicates undefined relative improvement, typically due to missing values or zero baselines.
- The `dixit` rows are mostly all-zero metrics, so they contribute ties rather than signal.
