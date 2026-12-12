# Report Vs OT

This report compares the logged results of our runs against the competitor numbers provided for Adamson and Norman. When a run had nonzero `test` metrics, those were used. Otherwise, the best validation snapshot by lowest pseudobulk MSE was used.

## Experiments Tried

- `baseline`: Default single-run training from the original `submit_all.sh` path.
  Logged runs found: `11` total, `10` with usable metrics.
- `no_potential`: Potential ablation runs without the potential network.
  Logged runs found: `5` total, `5` with usable metrics.
- `moe_no_potential`: Mixture-of-experts decoder without potential loss.
  Logged runs found: `20` total, `12` with usable metrics.
- `pathway_moe`: MoE runs with pathway supervision and routing/prior iterations.
  Logged runs found: `35` total, `5` with usable metrics.
- `pathway_moe_main3`: Pathway MoE with `main3.py` hybrid distribution loss.
  Logged runs found: `8` total, `3` with usable metrics.
- `cv5_unseen_perturbation`: Five-fold unseen-perturbation cross-validation runs.
  Logged runs found: `15` total, `5` with usable metrics.

## Notes On Metric Mapping

- Competitor `pert_mse` is compared to our `Average PseudoBulked MSE`.
- Competitor `pert_emd` is compared to our `Avg Exact EMD (euclidean)`; our logs also include Wasserstein-2 separately.
- Competitor `pert_r2` does not have a direct logged equivalent here. I report both our `PCC` and an approximate `PCC^2` view in the plots, but that is only a rough comparison.
- We do have a logged DE-gene MSE (`Average PseudoBulked MSE on DE genes`), but we do not have direct logged DE-only R2/PCC or DE-only EMD equivalents in these logs.

## Coverage

- Parsed `.out` logs: `94`
- Runs with usable metrics: `40`
- Output plots: [plots/family_metric_grid.png](plots/family_metric_grid.png), [plots/competitor_comparison.png](plots/competitor_comparison.png), [plots/run_phase_coverage.png](plots/run_phase_coverage.png)

## Best Available Family-Level Results

| Dataset | Family | Runs | Best W2 | Best EMD | Best MSE | Best DE MSE | Best PCC | Best Delta PCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adamson | `baseline` | 2 | 17.2140 | 17.0659 | 0.0096 | 0.1011 | 0.9866 | 0.5746 |
| Adamson | `no_potential` | 1 | 15.6769 | 15.5313 | 0.0081 | 0.0723 | 0.9888 | 0.6560 |
| Adamson | `moe_no_potential` | 2 | 14.9322 | 14.7814 | 0.0091 | 0.0819 | 0.9875 | 0.7538 |
| Adamson | `pathway_moe` | 1 | 15.0633 | 14.9203 | 0.0116 | 0.1287 | 0.9857 | 0.8318 |
| Dixit | `baseline` | 2 | 14.0367 | 13.9748 | 0.0112 | 0.0000 | 0.9265 | 0.7433 |
| Dixit | `no_potential` | 1 | 10.0379 | 9.8961 | 0.0033 | 0.0000 | 0.9781 | 0.9730 |
| Dixit | `moe_no_potential` | 2 | 9.6355 | 9.4746 | 0.0033 | 0.0000 | 0.9784 | 0.9602 |
| Dixit | `pathway_moe` | 1 | 9.6140 | 9.4545 | 0.0035 | 0.0000 | 0.9773 | 0.9515 |
| Dixit | `pathway_moe_main3` | 1 | 11.0558 | 10.8890 | 0.0040 | 0.0000 | 0.9768 | 0.5708 |
| Norman | `baseline` | 2 | 12.8902 | 12.7286 | 0.0189 | 0.5661 | 0.9559 | 0.2598 |
| Norman | `no_potential` | 1 | 11.4107 | 11.2523 | 0.0114 | 0.4965 | 0.9698 | 0.3742 |
| Norman | `moe_no_potential` | 2 | 10.2147 | 10.0311 | 0.0074 | 0.2613 | 0.9806 | 0.6321 |
| Norman | `pathway_moe` | 1 | 10.3741 | 10.1959 | 0.0087 | 0.2788 | 0.9779 | 0.6460 |
| Norman | `pathway_moe_main3` | 1 | 11.1911 | 10.9446 | 0.0100 | 0.5683 | 0.9739 | 0.1407 |
| Replogle K562 Essential | `baseline` | 2 | 22.0581 | 21.9339 | 0.0175 | 0.1980 | 0.9708 | 0.3441 |
| Replogle K562 Essential | `no_potential` | 1 | 21.9483 | 21.8200 | 0.0162 | 0.1948 | 0.9735 | 0.3552 |
| Replogle K562 Essential | `moe_no_potential` | 3 | 21.1307 | 20.9986 | 0.0151 | 0.2062 | 0.9753 | 0.3458 |
| Replogle K562 Essential | `pathway_moe` | 1 | 22.8021 | 22.6780 | 0.0231 | 0.3250 | 0.9608 | 0.2415 |
| Replogle RPE1 Essential | `baseline` | 2 | 21.3398 | 21.1840 | 0.0186 | 0.0632 | 0.9627 | 0.7530 |
| Replogle RPE1 Essential | `no_potential` | 1 | 20.2318 | 20.0661 | 0.0177 | 0.0911 | 0.9652 | 0.7041 |
| Replogle RPE1 Essential | `moe_no_potential` | 3 | 19.4481 | 19.2432 | 0.0180 | 0.0586 | 0.9646 | 0.7736 |
| Replogle RPE1 Essential | `pathway_moe` | 1 | 20.0422 | 19.8589 | 0.0241 | 0.0945 | 0.9530 | 0.6511 |
| Replogle RPE1 Essential | `pathway_moe_main3` | 1 | 20.8435 | 20.6878 | 0.0284 | 0.0945 | 0.9553 | 0.5705 |

## Competitor-Focused Comparison

### Adamson

- Competitor model: `ModelFlexibleEmbs`
- Competitor `pert_r2`: `0.3906`
- Competitor `pert_mse`: `0.0331`
- Competitor `pert_emd`: `14.6847`
- Competitor `pert_mse_de`: `0.1152`
- Best of our families by MSE: `no_potential` with `0.0081`
- Best of our families by EMD: `moe_no_potential` with `14.7814`
- Best of our families by PCC: `no_potential` with `0.9888`

### Norman

- Competitor model: `ModelFlexibleEmbs`
- Competitor `pert_r2`: `0.3913`
- Competitor `pert_mse`: `0.0173`
- Competitor `pert_emd`: `9.5476`
- Competitor `pert_mse_de`: `0.5742`
- Best of our families by MSE: `moe_no_potential` with `0.0074`
- Best of our families by EMD: `moe_no_potential` with `10.0311`
- Best of our families by PCC: `moe_no_potential` with `0.9806`

## Raw Experiment Inventory

### `baseline`

- `Adamson`: `3` logs
- `Dixit`: `2` logs
- `Norman`: `2` logs
- `Replogle K562 Essential`: `2` logs
- `Replogle RPE1 Essential`: `2` logs

### `cv5_unseen_perturbation`

- `Adamson`: `3` logs
- `Dixit`: `3` logs
- `Norman`: `3` logs
- `Replogle K562 Essential`: `3` logs
- `Replogle RPE1 Essential`: `3` logs

### `moe_no_potential`

- `Adamson`: `4` logs
- `Dixit`: `4` logs
- `Norman`: `4` logs
- `Replogle K562 Essential`: `4` logs
- `Replogle RPE1 Essential`: `4` logs

### `no_potential`

- `Adamson`: `1` logs
- `Dixit`: `1` logs
- `Norman`: `1` logs
- `Replogle K562 Essential`: `1` logs
- `Replogle RPE1 Essential`: `1` logs

### `pathway_moe`

- `Adamson`: `7` logs
- `Dixit`: `7` logs
- `Norman`: `7` logs
- `Replogle K562 Essential`: `7` logs
- `Replogle RPE1 Essential`: `7` logs

### `pathway_moe_main3`

- `Adamson`: `1` logs
- `Dixit`: `2` logs
- `Norman`: `2` logs
- `Replogle K562 Essential`: `1` logs
- `Replogle RPE1 Essential`: `2` logs
