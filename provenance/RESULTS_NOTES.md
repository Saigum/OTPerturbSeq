# Results extraction notes

## Selection and storage

The selected result paths were written to `results_manifest.json` before copying. The source tree `/home/saigum/Desktop/DistributedscNOT` was never modified. Staged files are independent copies. Byte-identical selected files share one stored copy with all source locations recorded; differing versions remain separate. ZIP central directories were inspected across all source ZIP files; see `archive_inventory.csv`. For each copied archive, relevant matched members have individual SHA-256 and in-archive destination pointers in `archive_member_inventory.csv`.

This results slice contains raw neural-OT foundation/transport/potential histories and tracking records, the four potential/no-potential ablation metric logs, potential/no-potential configuration files, OTGenePert objective ablations, the historical reportvsot bundle, historical reports, and upstream OTGenePert baseline bundles for comparison provenance. The historical comparison bundles preserve non-OT columns and authorship/run context. Retrieval-only checkpoint weights were excluded from unpacked selected run trees. Intact historical mixed-comparison ZIP archives can contain retrieval checkpoints, retained only as comparator context. Standalone retrieval research was excluded. The TAR ablation study is not part of this OT results slice. Additional OT artifacts in Norman seen-context, PCNet edge, single-gene, GEARS, and TxPert comparison bundles were included and are indexed in `results/RESULTS.md`. Neural OT source code is handled by the code snapshot workstream.

## Four potential ablation variants

The four logger CSVs identify four potential-variant runs by their exact variant names: `Pseudo_Bulk_MSE_Potential_2`, `Pseudobulk_MSE_potential`, `PseudoBulkMSEPotential`, and `PseudoBulkMSENoPotential`. The three test logs report PCC, delta-PCC, and W2 at step 306. The potential validation log records W2 through step 305; it is training-time validation, not test. These original files have no explicit dataset, model, split, fold, or seed fields, which remain unknown here. Although source keys are labelled `test/*`, the held-out status of that snapshot cannot be verified without the referenced split/run artifacts. These are four variant runs, not repeated seeds or fold averages. The consolidated `results/potential_ablation_metrics.csv` extracts only source values; no metric was recalculated. The third variant has poor terminal test values (PCC 0.36425986886024475, delta-PCC 0.02517054120407385, W2 44.149767502808515) and is kept.

## Historical report context

`reports/reportvsot` is a historical report assembled from 94 parsed `.out` logs according to its README. The report notes that when test metrics were unavailable, it used the best validation snapshot by lowest pseudobulk MSE. It also says competitor R² lacks a direct logged equivalent and displays PCC² only as a rough approximation. Do not treat PCC² as R². The referenced raw `.out` log files (including the `job_launch` references) are absent from the current source tree: `job_launch` contains only empty directory shells and `logs/` contains the four CSV metric logs. The report tables, plots, report code, and experiment inventory are preserved, but those underlying `.out` logs could not be staged.

Historical PDFs and plots are retained as archival claims rather than current conclusions. Mixed benchmark data and configurations remain context only. Retrieval-only checkpoint weights are omitted from unpacked selected run trees; intact historical mixed-comparison archives may contain those comparator payloads. OTGenePert model files were retained when their parent run path explicitly identified the OTGenePert model family (including `otgenepert` and `baseline_otgenepert` run paths). Retrieval prior checkpoints in mixed trees were omitted unless they remain encapsulated within an intact archive.

## Archive and source inventory gaps

- ZIP members were inspected by central directory. `archive_inventory.csv` records matching OT/potential/transport paths and counts. Relevant intact metric/comparison archives are separately selected in the manifest; other matched archives remain inventoried.
- `ot_runs/` has no meaningful run outputs (about 80 KB); populated evidence came from the root metric logs, benchmark runs, and historical reports.
- Large input datasets and embeddings are handled by the input-artifact workstream.
- No results were reconstructed from missing logs or inferred from plots.
