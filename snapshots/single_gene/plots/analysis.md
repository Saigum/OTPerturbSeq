# Single-Gene Benchmark Analysis

## Dataset-Level Findings

- Completed datasets in the latest `benchmark_status.csv`: norman
- Datasets with saved `summary.json` files across runs: adamson, dixit, norman
- Best DE-aware result: `adamson` with DE Pearson `0.977` and DE MSE `0.078`.
- `adamson` is much easier than `norman` for DE prediction: DE Pearson `0.977` vs `0.866`, and DE MSE `0.078` vs `0.252`.
- `norman` also shows weaker directional agreement at Top20 DE genes: `0.438` vs `0.863` on `adamson`.
- `norman` has much larger fold-change gaps (`0.931` overall; `46.548` for top upregulated genes), suggesting stronger misscaling on large responses.
- `dixit` has strong global reconstruction (`pearson=0.993`, `mse=0.0011`), but DE-specific metrics are missing in the saved summary, so it should not be compared head-to-head on DE quality.

## Perturbation-Level Findings

- `adamson` strongest `pearson_de`: `COPB1+ctrl` (1.000), `TTI2+ctrl` (0.994), `MANF+ctrl` (0.986).
- `adamson` weakest `pearson_de`: `DAD1+ctrl` (0.937), `CAD+ctrl` (0.965), `TMED2+ctrl` (0.974).
- `norman` strongest `pearson_de`: `ctrl+PTPN9` (0.984), `FOXL2+ctrl` (0.984), `ctrl+MEIS1` (0.980).
- `norman` weakest `pearson_de`: `COL2A1+ctrl` (0.499), `ctrl+COL2A1` (0.564), `PTPN9+ctrl` (0.596).

## Incomplete Runs

- `replogle_k562_essential` failed with return code `-9` after 500s (log: `benchmark_runs/single_gene/logs/20260529_203943/replogle_k562_essential.log`)
- `replogle_rpe1_essential` failed with return code `-9` after 2510s (log: `benchmark_runs/single_gene/logs/20260529_203943/replogle_rpe1_essential.log`)
- Both Replogle runs ended with signal-style return code `-9`, which is consistent with an external kill such as OOM or scheduler termination.

## Outputs

- `single_gene/plots/dataset_overview.png`
- `single_gene/plots/distribution_metrics.png`
- `single_gene/plots/direction_accuracy.png`
- `single_gene/plots/calibration_metrics.png`
- `single_gene/plots/per_perturbation_scatter.png`
- `single_gene/plots/dataset_metrics.csv`
- `single_gene/plots/per_perturbation_metrics.csv`
