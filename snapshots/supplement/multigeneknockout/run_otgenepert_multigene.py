#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")

import numba
_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

import scanpy as sc

from benchmark_runs.evaluate_saved_txpert_checkpoints import (
    build_condition_to_de_idx,
    collect_pvalues_exact,
    distribution_metrics_exact,
    mean_aggregated_pseudobulk_mse_exact,
    pseudobulk_delta_pearson_exact,
    pseudobulk_pearson_exact,
    sign_flip_exact,
)
from finnish_model import build_ot_gene_pert_model
from utils import perform_qc_log_data

from multigeneknockout import (
    build_multigene_ot_gene_pert_model,
    collect_multigene_ot_gene_pert_predictions,
    prepare_multigene_ot_gene_pert_data,
    train_multigene_ot_gene_pert_model,
)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle)


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def split_adata(adata: sc.AnnData, split_json_path: Path) -> tuple[sc.AnnData, sc.AnnData, sc.AnnData]:
    split = load_json(split_json_path)
    train_adata = adata[adata.obs["condition"].astype(str).isin(set(split["train_conds"]))].copy()
    val_adata = adata[adata.obs["condition"].astype(str).isin(set(split["val_conds"]))].copy()
    test_adata = adata[adata.obs["condition"].astype(str).isin(set(split["test_conds"]))].copy()
    return train_adata, val_adata, test_adata


def condition_predictions_to_int(
    predictions: dict[str, list[torch.Tensor]],
    idx2condition: dict[str, str],
) -> tuple[dict[int, list[torch.Tensor]], dict[int, str]]:
    out_predictions: dict[int, list[torch.Tensor]] = {}
    out_idx2condition: dict[int, str] = {}
    for idx, condition_key in enumerate(sorted(predictions)):
        out_predictions[idx] = predictions[condition_key]
        out_idx2condition[idx] = idx2condition.get(condition_key, condition_key)
    return out_predictions, out_idx2condition


def evaluate_predictions(
    *,
    predictions: dict[str, list[torch.Tensor]],
    idx2condition: dict[str, str],
    test_adata: sc.AnnData,
    seed: int,
) -> dict[str, float]:
    pred_int, idx2pert = condition_predictions_to_int(predictions, idx2condition)
    cond2de = build_condition_to_de_idx(test_adata)
    pvalues = collect_pvalues_exact(pred_int, test_adata, idx2pert)
    mse_metrics = mean_aggregated_pseudobulk_mse_exact(pred_int, test_adata, cond2de, idx2pert)
    signflip_metrics = sign_flip_exact(pred_int, test_adata, cond2de, idx2pert)
    pearson_metrics = pseudobulk_pearson_exact(pred_int, test_adata, idx2pert, cond2de)
    delta_metrics = pseudobulk_delta_pearson_exact(pred_int, test_adata, idx2pert, cond2de)
    dist_metrics = distribution_metrics_exact(pred_int, test_adata, idx2pert, seed=seed)
    return {
        "test/mse": float(mse_metrics["pertwide_mse"]),
        "test/de_mse": float(mse_metrics["pertwide_demse"]),
        "test/avg_pvalue": float(np.mean([np.mean(v) for v in pvalues.values()])) if pvalues else float("nan"),
        "test/pseudo_bulked_pcc": float(pearson_metrics["pcc_mean_gears"]),
        "test/pseudo_bulked_pcc_de": float(pearson_metrics["pcc_mean_gears_de"]),
        "test/pseudo_bulked_delta_pcc": float(delta_metrics["pcc_delta_mean"]),
        "test/pseudo_bulked_delta_pcc_de": float(delta_metrics["pcc_delta_mean_de"]),
        "test/signflip_percentage": float(signflip_metrics["pertwide_flip_all"]),
        "test/singflip_percentage_de": float(signflip_metrics["pertwide_flip_de"]),
        "test/wass2_dist": float(dist_metrics["wass2_mean"]),
        "test/emd_dist": float(dist_metrics["emd_mean"]),
        "test/sinkhorn_dist": float(dist_metrics["sinkhorn_mean"]),
        "test/sliced_wasserstein_dist": float(dist_metrics["sliced_wasserstein_mean"]),
        "test/mmd": float(dist_metrics["mmd_mean"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-gene retrieval-style OTGenePert from a repository config.")
    parser.add_argument("--config-path", type=Path, required=True)
    args = parser.parse_args()

    config = load_yaml(args.config_path)
    seed = int(config.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_cfg = config["model"]
    data_cfg = config["data"]
    training_cfg = config["training"]
    output_dir = Path(training_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adata = sc.read_h5ad(data_cfg["h5ad_path"])
    adata = perform_qc_log_data(adata)
    if data_cfg.get("use_hvg", False):
        adata = adata[:, adata.var["highly_variable"]].copy()
    train_adata, val_adata, test_adata = split_adata(adata, Path(data_cfg["split_json_path"]))

    artifacts = prepare_multigene_ot_gene_pert_data(
        adata=adata,
        train_adata=train_adata,
        val_adata=val_adata,
        test_adata=test_adata,
        batch_size=int(training_cfg.get("batch_size", 64)),
        dataset_name=model_cfg.get("ot_gene_pert_dataset_name") or Path(data_cfg["h5ad_path"]).stem,
        ot_gene_pert_root=model_cfg.get("ot_gene_pert_root", "./ot-gene-pert"),
        use_go=bool(model_cfg.get("ot_gene_pert_use_go", False)),
        use_string=bool(model_cfg.get("ot_gene_pert_use_string", False)),
        use_hig2vec=bool(model_cfg.get("ot_gene_pert_use_hig2vec", False)),
        hig2vec_path=model_cfg.get("ot_gene_pert_hig2vec_path"),
        use_pcnet_rw=bool(model_cfg.get("ot_gene_pert_use_pcnet_rw", False)),
        pcnet_graph_path=model_cfg.get("ot_gene_pert_pcnet_graph_path"),
        pcnet_walk_steps=int(model_cfg.get("ot_gene_pert_pcnet_walk_steps", 3)),
        pcnet_restart_prob=float(model_cfg.get("ot_gene_pert_pcnet_restart_prob", 0.15)),
    )

    model_type = str(model_cfg.get("ot_gene_pert_model_type", "flexible_embs"))
    if model_type.startswith("retrieval_"):
        model = build_multigene_ot_gene_pert_model(
            artifacts,
            n_genes=train_adata.shape[1],
            model_type=model_type,
            hidden_dim=int(model_cfg.get("ot_gene_pert_hidden_dim", 128)),
            latent_dim=int(model_cfg.get("ot_gene_pert_latent_dim", 96)),
            noise_dim=int(model_cfg.get("ot_gene_pert_noise_dim", 16)),
            low_rank=int(model_cfg.get("ot_gene_pert_low_rank", 128)),
            lora_rank=int(model_cfg.get("ot_gene_pert_lora_rank", 16)),
            dropout=float(model_cfg.get("ot_gene_pert_dropout", 0.05)),
            retrieval_topk=int(model_cfg.get("ot_gene_pert_retrieval_topk", 8)),
            retrieval_temperature=float(model_cfg.get("ot_gene_pert_retrieval_temperature", 0.2)),
            graph_mix_layers=int(model_cfg.get("ot_gene_pert_graph_mix_layers", 2)),
            graph_mix_topk=int(model_cfg.get("ot_gene_pert_graph_mix_topk", 8)),
            graph_mix_temperature=float(model_cfg.get("ot_gene_pert_graph_mix_temperature", 0.2)),
        )
    else:
        model = build_ot_gene_pert_model(
            artifacts,
            n_genes=train_adata.shape[1],
            ablation_model=model_cfg.get("ot_gene_pert_ablation"),
            model_type=model_type,
            hidden_dim=int(model_cfg.get("ot_gene_pert_hidden_dim", 128)),
            latent_dim=int(model_cfg.get("ot_gene_pert_latent_dim", 96)),
            noise_dim=int(model_cfg.get("ot_gene_pert_noise_dim", 16)),
            low_rank=int(model_cfg.get("ot_gene_pert_low_rank", 128)),
            lora_rank=int(model_cfg.get("ot_gene_pert_lora_rank", 16)),
            dropout=float(model_cfg.get("ot_gene_pert_dropout", 0.05)),
            retrieval_topk=int(model_cfg.get("ot_gene_pert_retrieval_topk", 8)),
            retrieval_temperature=float(model_cfg.get("ot_gene_pert_retrieval_temperature", 0.2)),
        )

    model, history = train_multigene_ot_gene_pert_model(
        artifacts,
        model,
        train_loader=artifacts.train_loader,
        val_loader=artifacts.val_loader,
        gene_embs=artifacts.gene_embs_list,
        device=device,
        max_epochs=int(training_cfg.get("num_epochs", 50)),
        early_stop_patience=int(training_cfg.get("ot_gene_pert_early_stop_patience", 20)),
        lr=float(training_cfg.get("lr_transport", 1e-3)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-5)),
        de_genes_coeff=float(training_cfg.get("ot_gene_pert_de_genes_coeff", 1.0)),
        mean_mse_coeff=float(training_cfg.get("ot_gene_pert_mean_mse_coeff", 0.15)),
        pretrain_epochs=int(training_cfg.get("ot_gene_pert_pretrain_epochs", 10)),
        pretrain_lr=float(training_cfg.get("ot_gene_pert_pretrain_lr", 1e-3)),
        recon_coeff=float(training_cfg.get("ot_gene_pert_recon_coeff", 0.01)),
        use_sinkhorn_loss=bool(training_cfg.get("ot_gene_pert_use_sinkhorn_loss", True)),
        only_sinkhorn_val=bool(training_cfg.get("ot_gene_pert_only_sinkhorn_val", False)),
        separate_deg_loss=bool(training_cfg.get("ot_gene_pert_separate_deg_loss", True)),
        pointwise_coeff=float(training_cfg.get("ot_gene_pert_pointwise_coeff", 0.0)),
        delta_cosine_coeff=float(training_cfg.get("ot_gene_pert_delta_cosine_coeff", 0.0)),
        delta_cosine_de_coeff=float(training_cfg.get("ot_gene_pert_delta_cosine_de_coeff", 0.0)),
        retrieved_prior_coeff=float(training_cfg.get("ot_gene_pert_retrieved_prior_coeff", 0.0)),
        de_gate_supervision_coeff=float(training_cfg.get("ot_gene_pert_de_gate_supervision_coeff", 0.0)),
        metric_pretrain_epochs=int(training_cfg.get("ot_gene_pert_metric_pretrain_epochs", 0)),
        metric_pretrain_lr=float(training_cfg.get("ot_gene_pert_metric_pretrain_lr", 1e-3)),
        freeze_metric_after_pretrain=bool(training_cfg.get("ot_gene_pert_freeze_metric_after_pretrain", False)),
    )

    torch.save(model.state_dict(), output_dir / "ot_gene_pert_model.pth")
    predictions, idx2condition = collect_multigene_ot_gene_pert_predictions(
        model,
        test_loader=artifacts.test_loader,
        gene_embs=artifacts.gene_embs_list,
        device=device,
        bank_gene_pert_idx=artifacts.bank_gene_pert_idx,
        bank_gene_pert_mask=artifacts.bank_gene_pert_mask,
        bank_deltas=artifacts.bank_deltas,
        bank_condition_names=artifacts.bank_condition_names,
        bank_condition_gene_sets=artifacts.bank_condition_gene_sets,
        apply_inference_bank_exclusion=True,
    )
    final_metrics = evaluate_predictions(
        predictions=predictions,
        idx2condition=idx2condition,
        test_adata=test_adata,
        seed=seed,
    )
    final_metrics["ot_gene_pert/train_loss_final"] = float(history["train_loss"][-1]) if history.get("train_loss") else float("nan")
    final_metrics["ot_gene_pert/val_loss_final"] = float(history["val_loss"][-1]) if history.get("val_loss") else float("nan")
    final_metrics["num_test_conditions_predicted"] = int(len(predictions))
    write_json(output_dir / "ot_gene_pert_metrics.json", final_metrics)
    write_json(output_dir / "condition_predictions_index.json", idx2condition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
