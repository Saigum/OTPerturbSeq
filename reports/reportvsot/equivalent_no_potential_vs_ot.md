# Equivalent `no_potential` vs OT-Gene-Pert Comparison

- Our side uses the `pcnet` (`no_potential`) family from `reportvsot/family_metric_summary.csv`.
- Their side uses `ot-gene-pert_results/results/*_model_summary_0.csv`.
- `their_pcc` is derived as `sqrt(pert_r2)` per your instruction.
- `ed` is compared directly as EMD.
- `their_w2` is unavailable in the OT-Gene-Pert summary CSVs, so the W2 panel only shows our value.

## Dataset Summary

| Dataset | Our PCC | Their PCC (=sqrt(r2)) | Our ED  | Their ED | Our W2  | Their W2 |
| ------- | -------:| ---------------------:| -------:| --------:| -------:| --------:|
| Adamson | 0.9888  | 0.6250                | 15.5313 | 14.6847  | 15.6769 | NA       |
| Norman  | 0.9698  | 0.6255                | 11.2523 | 9.5476   | 11.4107 | NA       |

- Plot: [plots/no_potential_vs_ot_equivalent.png](plots/no_potential_vs_ot_equivalent.png)
- CSV: [equivalent_no_potential_vs_ot.csv](equivalent_no_potential_vs_ot.csv)

## Availability Gaps

- `reportvsot` does not provide DE-only metrics equivalent to their DE tables for these runs.
- `ot-gene-pert_results` does not provide delta metrics or an explicit W2 column in the summary CSVs.
