# Code extraction notes

## Implementation and architecture

`src/neural_ot` is the primary implementation copied byte-for-byte into `snapshots/code/src/neural_ot/`. Its training entry point is a single-GPU weak optimal-transport trainer. The model module contains learned perturbation-conditioned transformer transport maps (`TransportMap`, `TransportMapAttn` and variants), scalar potential networks, graph/GO and PCNet variants, plus later AIDO-cell, FiLM, hypernetwork and shared-trunk experiments. The original dataset adapter reads AnnData/H5AD, samples controls and perturbations, carries perturbation IDs and optional DE gene indices, and can optionally use latent representations. This is retained as the implementation, not rewritten as a new toy model.

Root-level `models.py`, `datasets.py`, `main.py`, `utils.py`, `main3.py`, `new_main.py`, `refactored_main.py`, `neural_ode_main.py`, `neural_ode_models.py`, `trainers.py`, and `non_sets_models.py` are preserved under `snapshots/code/root/`. They are historical mixed experiment code and are not imported by the packaged CLI. `ot-gene-pert/` is a separate preserved experiment and is not the default trainer. License text is copied with project code.

The installable package under `runnable/otperturbseq/` contains torch-only model classes extracted from the original AST, with no runtime import of archived snapshots. Its trainer accepts H5AD or paired NPZ input and uses the historical alternating weak-OT structure: transport updates minimize minibatch entropic empirical OT plus directional and potential objectives; potential updates use the critic fake-minus-real objective with drift. Each batch is sampled from one perturbation condition, source-like latent noise is appended to transport inputs, and the T and critic optimizers alternate. The standalone noise width follows `max(16, genes // 64)` and the number of draws follows `model.z_size`. Group IDs are assigned from sorted non-control condition labels, while NPZ IDs use a caller-provided mapping that must remain consistent for inference. Paired NPZ keys are `control` and `perturbed` matrices `(N, genes)` plus integer `pertnum` `(N,)`. The evaluator applies a saved transport map to supplied control arrays and perturbation IDs. Data and output paths resolve relative to the selected configuration file. H5AD condition IDs follow sorted non-control training labels and are saved as `condition_names`; NPZ IDs are caller-defined and remain the caller's responsibility.

## Configurations and inputs

`configs/transport_potential.yaml` selects the transport-map plus potential path and points to `inputs/datasets/adamson.h5ad`. Portable configs accept H5AD or paired NPZ; graph/GO, latent, and external embedding modes are archive-only. The historical config bytes live only under `snapshots/configs/`. `configs/aido.yaml`, `film.yaml`, and `hypernetwork.yaml` select those implemented families; `no_potential.yaml` preserves the no-critic ablation. PCNet remains available only in the archived source: the portable trainer does not load its graph edge inputs. The source's historical `configs/config.yaml` bytes are preserved at `snapshots/configs/neural_ot_original.yaml`; it uses machine-specific Kaggle/scratch paths and is archival only.

H5AD training requires `obs.condition` and `obs.split` containing a `train` partition; no split is inferred and no full-dataset train is performed. Gene features are read from `X`. NPZ is treated as a caller-provided prepartitioned training set. The portable package does not yet consume `obsm.X_enc`, `obsm.X_aido_cell`, GRN/PCNet edges, GO files, conditional potential embeddings, or external perturbation embeddings. The AIDO family uses the local head architecture with random initialization. The portable trainer does not perform foundation distillation or consume the available `X_aido_cell` field. The exact copied inputs and their availability are recorded in `provenance/INPUTS.md` and `provenance/inputs_manifest.json`. Additional archived experiment configs and source variants are catalogued in `provenance/supplement_manifest.json`.

## Commands

From the project root:

```bash
python3 runnable/train.py --help
python3 runnable/train.py --check-config --config configs/transport_potential.yaml
python3 runnable/train.py --config configs/transport_potential.yaml
python3 -m otperturbseq.evaluate --help
```

Install `requirements.txt` for the portable package. `requirements-historical.txt` lists optional archival dependencies and is not a validated lockfile. CUDA is optional; full training performance depends on hardware and dataset size.

## Attribution and provenance

All copied source paths, destination paths, source SHA-256 values, experiment identity, and classification are indexed in `provenance/code_manifest.json` against the pre-copy inventory. Source revision recorded at extraction: `dd07b19d9f6ed014d508e27fccf3e423a35f4861`. Source tree was read-only. `snapshots/code/` is project code; `snapshots/upstream/ot-gene-pert/` is the separate upstream experiment dependency. The source license is in `snapshots/code/00.LICENSE`.

## Limitations and unsupported paths

Several historical files are mixed with retrieval, TAR/C0-TA Entmax, unrelated analyses, hard-coded paths, or stale experiment-specific assumptions; they remain excluded from runnable imports. No standalone retrieval implementation is included in `runnable/`. SharedTrunkTransportPotentialNetwork in the archived models currently has a `pass` forward, so it is not advertised as runnable. The extracted portable trainer supports transport_potential, AIDO head, FiLM, hypernetwork, and no-potential configurations. AIDO's model here is the source's expression-to-foundation distillation head; it does not download or bundle external foundation weights. Graph/GO, VAE/AE latent decoding, GEARS integration, PCNet budgeting, and contrastive pretraining require their external inputs and dependencies and are not verified end-to-end. Source files retain historical defects and optional paths that may need environment-specific fixes.

## Checks run

- `python3 runnable/train.py --help` and `--check-config` for the default config.
- All five portable YAML files loaded with PyYAML and CLI `--check-config`.
- With `/home/saigum/envs/meshgen/bin/python` (PyTorch 2.7.1 CPU execution), Imported the standalone package without source snapshots. Ran synthetic forward, loss, backward, state-dict save/load for transport, AIDO, FiLM, hypernetwork and no-potential variants. Ran one-epoch tiny NPZ CPU fits and a checkpoint-based prediction round trip. Scanpy is not required by the portable package; the archived source import currently hits an installed Scanpy/Numba cache incompatibility.
- No full-data training or evaluation was run.

## Portable refactor boundaries

The portable loop is a subset of the archived research pipeline. It uses the original `TransportMap` (rather than all historical transport variants), the selected potential classes, GeomLoss, and alternating optimizers. It omits DEG-weighted transport, variance/covariance penalties, foundation pretraining, historical split construction, historical metric scoring, early stopping and cross-validation orchestration. Its predictions and checkpoints are not claimed numerically equivalent to a historical run. Archived checkpoints require their original model construction and cannot be assumed compatible with `otperturbseq-evaluate`. The prediction command only generates arrays; it does not assign test status or score historical metrics.

The full source disposition ledger is `source_disposition.csv`; `historical_syntax_audit.json` annotates preserved syntax errors. Broken snapshots and unfinished shared-trunk experiments are not supported commands.

## Final independent verification

`verification_runtime.json` records tests of an offline wheel installation from a separate working directory: all five config files, original model AST equality, small alternating CPU fits, transport and potential checkpoint restoration, fresh-process seeded prediction, H5AD train-partition selection, and rejection of unsupported conditional potentials. The hypernetwork draws noise internally even during evaluation, so round-trip comparisons restore the same random state. `installation_verification.json` confirms the tested installed package matches the portable source and configs byte-for-byte.

To repeat the runtime checks in an environment with the package dependencies installed:

```bash
python3 tools/verify_runtime.py
python3 tools/check_documentation.py
```

`tools/verify_preservation.py` also checks the original source tree and therefore requires its recorded local source location. The portable package itself does not require that tree.
