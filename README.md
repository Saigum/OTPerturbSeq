# OTPerturbSeq

Can a perturbation-conditioned transport map learn how a population of control cells shifts under a genetic perturbation, and what changes when training adds a learned scalar potential? OTPerturbSeq collects the original DistributedscNOT neural optimal transport (OT) experiments on that question and the later OT extensions. The model predicts a population of expression profiles from control cells. It learns by matching predicted and observed distributions of cells without one-to-one correspondence. [Original neural OT source](snapshots/code/src/neural_ot/) · [Historical project report](reports/legacy_report/perturbation_report_source.pdf)

The original work explored gene-wise transformer transport maps, potential and no-potential objectives, perturbation-conditioned critics, and external perturbation embeddings. Later experiments include AIDO-cell, FiLM and hypernetwork variants, GO and PCNet priors, pathway mixture-of-experts models, and objective ablations built around the upstream OTGenePert model. TAR, C0-TA, Entmax and standalone retrieval experiments are outside the project scope. Intact historical comparison archives can contain retrieval files alongside their OT evidence. [Code notes](provenance/CODE_NOTES.md) · [Results index](results/RESULTS.md)

## What runs in the portable package

The installable package uses PyTorch model classes extracted from the original source with Python's AST. Its trainer samples one perturbation per minibatch and appends random noise to the controls. It updates the transport map using debiased entropic OT from GeomLoss, a cosine penalty on the direction of the mean expression shift, and a learned potential term when enabled. With a potential, training alternates transport updates and critic updates that score generated and observed cells. [Trainer](runnable/otperturbseq/train.py)

| Config | Portable model |
| --- | --- |
| [`transport_potential.yaml`](configs/transport_potential.yaml) | Transformer transport map with a scalar critic |
| [`no_potential.yaml`](configs/no_potential.yaml) | Same transport architecture with the critic disabled |
| [`aido.yaml`](configs/aido.yaml) | Transport map with the AIDO-cell potential head architecture, initialized from random weights |
| [`film.yaml`](configs/film.yaml) | Transport map with a FiLM potential |
| [`hypernetwork.yaml`](configs/hypernetwork.yaml) | Hypernetwork transport map with a scalar potential |

The AIDO preset trains the critic on expression. Pretrained foundation weights and the original distillation stage using `obsm.X_aido_cell` are outside the portable training path. The archive holds the conditional-potential, external embedding, GO, graph, latent, PCNet and mixture-of-experts code and configurations. Reproducing those settings requires their original entry points, inputs and environments. [Portable model classes](runnable/otperturbseq/models.py) · [Archived source and configurations](snapshots/)

## Install and train

From the project root with Python 3.10 or newer, install the portable package and check the configuration. [Package metadata](pyproject.toml)

```bash
python3 -m pip install -e .
otperturbseq --config configs/transport_potential.yaml --check-config
```

The config check prints resolved input and output paths. Relative values for `data.h5ad_path` and `training.output_dir` resolve from the directory containing the YAML file. The archive has a separate, unpinned dependency list. [Historical requirements](requirements-historical.txt)

Prepare one of the following inputs and set `data.h5ad_path` in your configuration to its path. The same setting accepts either format.

| Format | Required training data |
| --- | --- |
| H5AD | Expression in `X`, an existing `obs.split == 'train'` partition, and both `obs.condition == 'ctrl'` controls and other condition labels within that partition. The checkpoint records the sorted training condition labels in `condition_names`, indexed from zero. |
| NPZ | Prepartitioned training data with finite `control` and `perturbed` expression arrays of shape `(N, G)` and an integer `pertnum` array of shape `(N,)`. Supply nonnegative IDs and keep your own ID-to-condition mapping. The rows supply minibatch samples and the OT loss compares their distributions. |

The local Adamson H5AD has 68,603 cells, 5,060 genes and an `obsm.X_aido_cell` field. It lacks `obs.split`, so the bundled training presets need a prepared input before they can run. The historical runs name other processed inputs, and compatibility with those runs remains unverified. The input directory also holds 200- and 1,000-dimensional HiG2Vec embeddings, GO graphs and annotations, gene identifier maps and the PCNet graph for the archived experiments. [Input inventory](provenance/INPUTS.md) · [Adamson metadata](provenance/adamson_input_metadata.json)

After setting the input path, run training. With the preset output path, the trainer writes `outputs/transport_potential/checkpoint.pt`.

```bash
otperturbseq --config configs/transport_potential.yaml --device cpu
```

## Predict from a checkpoint

Use the same gene order and preprocessing as training for `control.npy` of shape `(N, G)`. Supply one integer perturbation ID per row in `pertnum.npy` using the training ID mapping. The portable models use learned perturbation IDs, so this command applies the map to conditions represented during training. The evaluator reads model settings from the checkpoint and saves an `(N, G)` NumPy prediction array. [Prediction entry point](runnable/otperturbseq/evaluate.py)

```bash
otperturbseq-evaluate \
  --checkpoint outputs/transport_potential/checkpoint.pt \
  --control-npy control.npy \
  --pertnum-npy pertnum.npy \
  --output predicted.npy \
  --device cpu \
  --seed 0
```

The prediction command performs inference only. Computing metrics requires observed perturbed cells and a separately defined evaluation split. The archive contains historical scoring and cross-validation code. The portable evaluator expects the package's `checkpoint.pt` format, and compatibility with archived weights has not been established. [Experiment metadata](results/experiment_index.csv)

## Results

Pseudobulk PCC compares mean predicted and observed expression profiles. Delta-PCC compares their changes from the control mean. W2 is the logged Wasserstein-2 distance between cell distributions. The source reports earth mover's distance (EMD) separately. The coefficient of determination (R²) is a distinct metric. Some archival plots transform PCC or R² for display, so use the original values when comparing either metric. [Historical metric definitions](reports/legacy_report/perturbation_report_source.pdf) · [Report comparison notes](reports/reportvsot/README.md)

### Potential ablation

Each row is one logged variant snapshot. The dataset, split, seed and fold are unknown. The `test/*` labels identify the logger fields at step 306, with held-out status unverified. Step 305 records training-time validation W2. These snapshots provide no estimate of variation across repeats or folds. [Consolidated CSV](results/potential_ablation_metrics.csv)

| Logged variant | Test PCC (306) | Test delta-PCC (306) | Test W2 (306) | Validation W2 (305) |
| --- | ---: | ---: | ---: | ---: |
| `Pseudo_Bulk_MSE_Potential_2` | 0.9781694412231445 | 0.6954695201582379 | 24.585057872347164 | 24.4466780446723 |
| `Pseudobulk_MSE_potential` | 0.9796683192253113 | 0.6672388464212418 | 24.617959741861043 | 24.63049961166875 |
| `PseudoBulkMSEPotential` | 0.36425986886024475 | 0.02517054120407385 | 44.149767502808515 | 44.33579083977044 |
| `PseudoBulkMSENoPotential` | 0.9833020567893982 | 0.6900086683385512 | 23.78051834455984 | 23.446387083311272 |

The table uses the original logger values. [Test PCC](results/legacy_pcc_log.csv) · [Test delta-PCC](results/legacy_delta_pcc_log.csv) · [Test W2](results/legacy_test_wass2_log.csv) · [Validation W2](results/legacy_potential_log.csv)

![Historical test PCC, delta-PCC and W2 snapshots and validation W2 traces for three potential ablation variants](reports/legacy_report/VariantMetrics.png)

The historical figure omits `PseudoBulkMSEPotential`, the run with the lowest PCC and the highest W2 in the table. [Historical report](reports/legacy_report/perturbation_report_source.pdf)

### Baselines and historical comparisons

The archived v3 benchmark has upstream OTGenePert metrics and split files for Adamson, Dixit, Norman, and the Replogle K562 and RPE1 essential-gene datasets. The run-local split files match the dataset-level split files. `ctrl` is the only condition shared between the recorded train, validation and test lists. This verifies the recorded holdout at the perturbation-label level. The Adamson baseline logs test PCC of 0.9790 across a split with 18 non-control test conditions. Dixit logs zero for every test metric except average p-value, which is `NaN`. Those fields cannot support a test comparison. The checks confirm split metadata and logged values. An evaluation rerun and cell-level leakage audit would require the processed datasets. [Baseline bundle](snapshots/otgenepert_vs_retrieval_v3/) · [Split checks](provenance/README_CHECKS.md)

The full-set and highly variable gene subset objective ablations are project experiments using the OTGenePert model. Their summaries log `test/*` metrics and separate training and validation losses, with no split identifiers. The original neural OT run history records training and validation metrics. [Full-set ablation](results/fullset_ablation_summary.csv) · [Highly variable gene subset ablation](results/hvg_subset_ablation_summary.csv) · [Neural OT run history](results/neural_ot_training_validation_history.csv)

![Archived reportvsot family metric grid by dataset, combining available test results with validation fallback](reports/reportvsot/plots/family_metric_grid.png)

This plot comes from `reportvsot`, which used the validation snapshot with lowest pseudobulk MSE when usable test metrics were missing. The project report also preserves slide claims about particular variants and comparisons. The archived split and metric records do not establish a common held-out comparison between the project models and OTGenePert. [Historical comparison report](reports/reportvsot/README.md) · [Project report and slides](reports/legacy_report/)

## Reproduction and attribution

The portable package is a narrower refactor of the archived experimental code. Checks cover small synthetic CPU runs. Full-data training and historical evaluation were not reproduced. The project's original neural OT checkpoints were not found, `ot_runs/` and `job_launch/` contained empty run directories, and the 94 underlying `.out` logs named by `reportvsot` were unavailable. Some upstream OTGenePert checkpoints are preserved with their benchmark artifacts. [Code checks](provenance/CODE_NOTES.md) · [Missing artifacts](provenance/RESULTS_NOTES.md)

The project code comes from DistributedscNOT. The separate upstream OTGenePert source and baseline artifacts retain their original provenance. The archived project license file and source headers are preserved. The exact reuse terms for the copied data, embeddings and graphs have not been established. Files larger than 100 MiB are retained locally and ignored by Git. [Upstream source snapshot](snapshots/upstream/ot-gene-pert/) · [Source license file](snapshots/code/00.LICENSE) · [Large files](provenance/large_files.json)

## Repository layout

| Path | Contents |
| --- | --- |
| [`runnable/otperturbseq/`](runnable/otperturbseq/) and [`configs/`](configs/) | Installable code and portable presets |
| [`snapshots/`](snapshots/) | Original source, historical configs, upstream code and benchmark bundles |
| [`inputs/`](inputs/) | Local input copies |
| [`results/`](results/) | Metric tables, [artifact index](results/index.csv) and [experiment index](results/experiment_index.csv) |
| [`figures/`](figures/) and [`reports/`](reports/) | Historical plots, reports and comparison material |
| [`provenance/`](provenance/) | [Extraction manifest](provenance/extraction_manifest.json), [duplicate locations](provenance/duplicate_locations_manifest.json), [source disposition](provenance/source_disposition.csv) and verification records |
