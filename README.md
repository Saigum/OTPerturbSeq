# OTPerturbSeq

Neural optimal transport for single-cell perturbation prediction.

OTPerturbSeq learns how populations of control cells respond to genetic perturbations. A stochastic map uses the perturbation identity to generate gene expression profiles. Training uses population measurements and optimal transport to match the generated distribution to that of observed perturbed cells, without pairing individual control and perturbed cells.

We study how the transport architecture and a learned scalar potential affect the predicted population response. The potential adds a learned training signal to distribution matching. FiLM and hypernetwork variants change how the model uses expression context and perturbation identity. The portable PyTorch package has five tested presets for these experiments; the original implementations, configurations and experimental artifacts are preserved alongside it.

[Quickstart](#quickstart) · [Experiments](#experiments) · [Model presets](#model-presets) · [Full results index](results/RESULTS.md)

## Research focus

To predict a population response, the transport map uses random noise to produce multiple outputs for each control cell. The OT objective compares the generated and observed cell distributions, and a cosine penalty aligns the direction of the mean expression change. With a potential enabled, training alternates between transport and critic updates. [Training implementation](runnable/otperturbseq/train.py)

The research code explores this formulation with conditional potentials, external perturbation embeddings, GO and PCNet priors, and pathway mixture-of-experts decoders. Other experiments extend the upstream OTGenePert model through objective ablations and model variants. The upstream source and baseline results are attributed separately. [Original neural OT implementation](snapshots/code/src/neural_ot/) · [Upstream OTGenePert](snapshots/upstream/ot-gene-pert/) · [Code and model scope](provenance/CODE_NOTES.md)

## Experiments

The experiments measure agreement in absolute expression, changes caused by the perturbation, and distance between cell distributions. Pseudobulk PCC compares mean expression profiles, while delta-PCC compares their changes from the control mean. The original logs keep Wasserstein-2 distance, EMD and R² separate.

### OTGenePert objective study

The run with the full objective recorded PCC **0.9931** and delta-PCC **0.7512**. The `no_mean` variant recorded delta-PCC **0.6731**. All objective variants appear below, with their source values in the original [full-set ablation CSV](results/fullset_ablation_summary.csv).

| Objective variant | PCC | Delta-PCC | MSE |
| --- | ---: | ---: | ---: |
| `full` | 0.9931 | 0.7512 | 0.004213 |
| `no_de` | 0.9928 | 0.7374 | 0.004368 |
| `no_recon` | 0.9931 | 0.7472 | 0.004120 |
| `no_mean` | 0.9917 | 0.6731 | 0.005250 |
| `no_aux` | 0.9929 | 0.7380 | 0.004291 |

Each row is an individual logged `test/*` snapshot from project experiments using OTGenePert. The summary does not identify the dataset, split, seed or fold. A separate objective-ablation record is available in the [highly variable gene subset study](results/hvg_subset_ablation_summary.csv).

### Transport and potential experiments

The archive holds potential/no-potential snapshots, training histories and later architecture studies. The original neural OT history keeps training and validation metrics separate. The historical comparison report covers Adamson, Dixit, Norman and the Replogle K562 and RPE1 essential-gene datasets. [Training and validation history](results/neural_ot_training_validation_history.csv) · [Historical research report](reports/legacy_report/perturbation_report_source.pdf)

<details>
<summary>Complete potential ablation: four logged variants</summary>

Each row records one variant snapshot. Its dataset, split, seed and fold are unknown, and its held-out status has not been verified. The test-labelled fields come from step 306, and validation W2 comes from step 305. [Consolidated CSV](results/potential_ablation_metrics.csv)

| Logged variant | Test PCC (306) | Test delta-PCC (306) | Test W2 (306) | Validation W2 (305) |
| --- | ---: | ---: | ---: | ---: |
| `Pseudo_Bulk_MSE_Potential_2` | 0.9781694412231445 | 0.6954695201582379 | 24.585057872347164 | 24.4466780446723 |
| `Pseudobulk_MSE_potential` | 0.9796683192253113 | 0.6672388464212418 | 24.617959741861043 | 24.63049961166875 |
| `PseudoBulkMSEPotential` | 0.36425986886024475 | 0.02517054120407385 | 44.149767502808515 | 44.33579083977044 |
| `PseudoBulkMSENoPotential` | 0.9833020567893982 | 0.6900086683385512 | 23.78051834455984 | 23.446387083311272 |

[Test PCC](results/legacy_pcc_log.csv) · [Test delta-PCC](results/legacy_delta_pcc_log.csv) · [Test W2](results/legacy_test_wass2_log.csv) · [Validation W2](results/legacy_potential_log.csv)

![Historical potential-ablation visualization covering three of the four logged variants](reports/legacy_report/VariantMetrics.png)

The historical figure shows three variants. The table above includes the fourth, `PseudoBulkMSEPotential`, as well.

</details>

The archived upstream baselines offer another point of reference. The v3 OTGenePert Adamson baseline recorded PCC **0.9790**, with 18 non-control test conditions in its recorded split. These are OTGenePert baseline scores from a separate evaluation record. [Baseline artifacts](snapshots/otgenepert_vs_retrieval_v3/) · [Split verification](provenance/README_CHECKS.md) · [Experiment metadata](results/experiment_index.csv)

Historical `reportvsot` comparisons sometimes use validation snapshots when test results are missing. The plots and slide claims keep their original test/validation scope. [Comparison methodology](reports/reportvsot/README.md) · [Complete artifact index](results/index.csv)

## Model presets

All five configurations use the same training and prediction interface in the portable package.

| Preset | Transport and potential |
| --- | --- |
| [`transport_potential.yaml`](configs/transport_potential.yaml) | Transformer transport map with a scalar critic |
| [`no_potential.yaml`](configs/no_potential.yaml) | Same transport architecture with the critic disabled |
| [`film.yaml`](configs/film.yaml) | Transport map with a FiLM potential |
| [`hypernetwork.yaml`](configs/hypernetwork.yaml) | Hypernetwork transport map with a scalar potential |
| [`aido.yaml`](configs/aido.yaml) | Transport map with the local AIDO-cell potential head architecture |

The AIDO preset trains its critic on expression, starting from random weights. The portable path does not include foundation distillation. The archive preserves experiments with conditional potentials, external embeddings, GO, graph, latent, PCNet and mixture-of-experts settings. [Model classes](runnable/otperturbseq/models.py) · [Archived configurations](snapshots/)

Checks cover installation, all five presets, synthetic CPU training, checkpoint restoration and seeded prediction. [Runtime checks](provenance/verification_runtime.json) · [Installation verification](provenance/installation_verification.json)

## Quickstart

Use Python 3.10 or newer and run these commands from the project root:

```bash
python3 -m pip install -e .
otperturbseq --config configs/transport_potential.yaml --check-config
```

Point `data.h5ad_path` to your prepared training input. Data and output paths written as relative paths resolve from the directory containing the YAML file.

| Input | Required contents |
| --- | --- |
| H5AD | Expression in `X`; an existing `obs.split == 'train'` partition containing `obs.condition == 'ctrl'` controls and perturbed conditions. The checkpoint saves sorted training labels as `condition_names`. |
| NPZ | Prepartitioned training arrays: finite `control` and `perturbed` matrices `(N, G)` and nonnegative integer `pertnum` IDs `(N,)`. Keep the ID-to-condition mapping consistent for prediction. |

The local Adamson input has 68,603 cells and 5,060 genes, along with `obsm.X_aido_cell`. It lacks `obs.split`, so you need to define a training partition. HiG2Vec embeddings, GO resources, identifier maps and the PCNet graph are also kept for the archived experiments. [Input inventory and preparation requirements](provenance/INPUTS.md)

Once the input path is set, train the default model:

```bash
otperturbseq --config configs/transport_potential.yaml --device cpu
```

The default preset writes its checkpoint to `outputs/transport_potential/checkpoint.pt`. Each of the other presets has its own output directory.

### Generate expression predictions

Supply control expression in the same gene order used for training, with one training perturbation ID per row. The evaluator loads the model configuration from the checkpoint and saves an `(N, G)` NumPy array.

```bash
otperturbseq-evaluate \
  --checkpoint outputs/transport_potential/checkpoint.pt \
  --control-npy control.npy \
  --pertnum-npy pertnum.npy \
  --output predicted.npy \
  --device cpu \
  --seed 0
```

The command generates predictions; computing metrics also requires observed perturbed cells and an explicit evaluation split. The evaluator expects the portable `checkpoint.pt` format. Compatibility with archived checkpoints has not been verified. [Prediction implementation](runnable/otperturbseq/evaluate.py)

## Scope and provenance

The portable package covers part of the original research pipeline. Full-data training and historical evaluation have not been reproduced. The original neural OT checkpoints and the raw `.out` logs referenced by `reportvsot` were unavailable. The retained OTGenePert checkpoints are indexed with their own experiments. [Reproduction notes](provenance/CODE_NOTES.md) · [Results provenance](provenance/RESULTS_NOTES.md)

The runnable code comes with the original source snapshots, hashes and experiment metadata. The archive preserves the project license and upstream headers, and copied input resources keep their original provenance. Large assets are kept locally and ignored by Git. [Source license](snapshots/code/00.LICENSE) · [Extraction manifest](provenance/extraction_manifest.json) · [Large-file inventory](provenance/large_files.json)

## Repository layout

| Path | Contents |
| --- | --- |
| [`runnable/otperturbseq/`](runnable/otperturbseq/) and [`configs/`](configs/) | Portable models, training, prediction and presets |
| [`results/`](results/) | Metric tables and experiment indexes |
| [`figures/`](figures/) and [`reports/`](reports/) | Existing plots, research reports and historical comparisons |
| [`snapshots/`](snapshots/) | Original implementations, historical configurations and upstream dependencies |
| [`inputs/`](inputs/) | Available datasets, embeddings, graphs and mappings |
| [`provenance/`](provenance/) | Artifact hashes, source locations, scope notes and verification records |
