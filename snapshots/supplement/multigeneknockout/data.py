from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import os
import numpy as np
import numba
import pandas as pd
import torch

os.environ.setdefault("NUMBA_CACHE_DIR", "./numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "./matplotlib")
_original_numba_njit = numba.njit


def _non_caching_njit(*args, **kwargs):
    kwargs["cache"] = False
    return _original_numba_njit(*args, **kwargs)


numba.njit = _non_caching_njit

import scanpy as sc

from finnish_model import (
    _adata_mean_vector,
    _build_de_gene_masks,
    _build_pcnet_random_walk_tensor,
    _ensure_gene_name_column,
    _filter_conditions_with_embeddings,
    _load_hig2vec_embeddings,
    _load_llm_embeddings,
    _load_ot_gene_pert_modules,
)

from .perturbations import (
    build_condition_gene_idx_map,
    condition_gene_set,
    condition_is_control,
    parse_condition_genes,
    pad_condition_gene_indices,
)


@dataclass
class MultiGeneOTGenePertArtifacts:
    modules: dict[str, Any]
    gene_embs_list: list[torch.Tensor]
    train_loader: Any
    val_loader: Any
    test_loader: Any
    use_go: bool
    use_string: bool
    train_ctrl_mean: Optional[torch.Tensor]
    bank_gene_pert_idx: Optional[torch.Tensor]
    bank_gene_pert_mask: Optional[torch.Tensor]
    bank_deltas: Optional[torch.Tensor]
    bank_condition_names: Optional[list[str]]
    bank_condition_gene_sets: Optional[list[frozenset[str]]]
    condition_gene_idx: dict[str, list[int]]
    pert_gene_to_idx: dict[str, int]

    @property
    def bank_primary_pert_names(self) -> None:
        """Compatibility with finnish_model.train_ot_gene_pert_model.

        The single-gene trainer can exclude a bank entry either by exact
        condition name or by matching the primary perturbed gene. Multi-gene
        conditions do not have a valid primary gene, so this deliberately
        disables primary-gene exclusion while preserving exact-condition
        exclusion.
        """
        return None


def _load_interaction_tensor(*args, **kwargs):
    # Compatibility shim for the private helper's historical name.
    from finnish_model import _load_interaction_tensor as load_interaction_tensor

    return load_interaction_tensor(*args, **kwargs)


def _available_conditions(*adatas: sc.AnnData) -> pd.Index:
    return pd.Index(
        np.concatenate([adata.obs["condition"].astype(str).unique() for adata in adatas])
    ).unique()


def _all_perturbed_genes(conditions: pd.Index) -> list[str]:
    return sorted({gene for condition in conditions for gene in parse_condition_genes(str(condition))})


def _build_loader(
    *,
    get_data,
    split_adata: sc.AnnData,
    condition_gene_idx: dict[str, list[int]],
    de_genes: Optional[dict[str, np.ndarray]],
    batch_size: Optional[int],
):
    split_ctrl = split_adata[split_adata.obs["condition"].astype(str) == "ctrl"].copy()
    split_pert = split_adata[split_adata.obs["condition"].astype(str) != "ctrl"].copy()
    split_perts = split_pert.obs["condition"].astype(str).unique()
    return get_data(
        split_ctrl,
        split_pert,
        condition_gene_idx,
        de_genes,
        split_perts,
        batch_size=batch_size,
        max_batch_size=None,
    )


def prepare_multigene_ot_gene_pert_data(
    *,
    adata: sc.AnnData,
    train_adata: sc.AnnData,
    val_adata: sc.AnnData,
    test_adata: sc.AnnData,
    batch_size: int,
    dataset_name: str,
    ot_gene_pert_root: str,
    use_go: bool,
    use_string: bool,
    use_hig2vec: bool = False,
    hig2vec_path: Optional[str] = None,
    use_pcnet_rw: bool = False,
    pcnet_graph_path: Optional[str] = None,
    pcnet_walk_steps: int = 3,
    pcnet_restart_prob: float = 0.15,
) -> MultiGeneOTGenePertArtifacts:
    modules = _load_ot_gene_pert_modules(ot_gene_pert_root)
    dataset_root = modules["root"]
    get_data = modules["data"].get_data

    adata = _ensure_gene_name_column(adata)
    train_adata = _ensure_gene_name_column(train_adata)
    val_adata = _ensure_gene_name_column(val_adata)
    test_adata = _ensure_gene_name_column(test_adata)

    gene_embs_map = _load_llm_embeddings(dataset_root)
    train_adata = _filter_conditions_with_embeddings(train_adata, gene_embs_map)
    val_adata = _filter_conditions_with_embeddings(val_adata, gene_embs_map)
    test_adata = _filter_conditions_with_embeddings(test_adata, gene_embs_map)

    genes = train_adata.var["gene_name"].astype(str).to_numpy()
    feature_ids = train_adata.var.index.astype(str).to_numpy()
    conditions = _available_conditions(train_adata, val_adata, test_adata)
    pert_genes = _all_perturbed_genes(conditions)
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    pert_gene_to_idx = {gene: idx for idx, gene in enumerate(pert_genes)}
    condition_gene_idx = build_condition_gene_idx_map(conditions, pert_gene_to_idx, strict=True)

    emb_dim = len(next(iter(gene_embs_map.values())))
    gene_llm = np.zeros((len(pert_genes), emb_dim), dtype=np.float32)
    for idx, gene in enumerate(pert_genes):
        gene_llm[idx] = gene_embs_map[gene]
    gene_embs_list = [torch.tensor(gene_llm, dtype=torch.float32)]

    if use_hig2vec:
        if not hig2vec_path:
            raise ValueError("use_hig2vec=True requires hig2vec_path")
        hig2vec_map = _load_hig2vec_embeddings(hig2vec_path)
        hig2vec_dim = len(next(iter(hig2vec_map.values())))
        hig2vec_tensor = np.zeros((len(pert_genes), hig2vec_dim), dtype=np.float32)
        for idx, gene in enumerate(pert_genes):
            if gene in hig2vec_map:
                hig2vec_tensor[idx] = hig2vec_map[gene]
        gene_embs_list.append(torch.tensor(hig2vec_tensor, dtype=torch.float32))

    if use_go:
        go_path = dataset_root / "dataset" / f"go_{dataset_name}.csv"
        if dataset_name == "replogle_rpe1_essential_short":
            go_path = dataset_root / "dataset" / "go_replogle_rpe1_essential.csv"
        if not go_path.exists():
            raise FileNotFoundError(f"Missing GO interaction file: {go_path}")
        gene_embs_list.append(
            _load_interaction_tensor(
                go_path,
                source_col="source",
                target_col="target",
                value_col="importance",
                pert_gene_to_idx=pert_gene_to_idx,
                gene_to_idx=gene_to_idx,
                cache_root=dataset_root / "dataset" / "interaction_cache",
            )
        )

    if use_string:
        string_path = dataset_root / "dataset" / "string_db.parquet"
        if not string_path.exists():
            raise FileNotFoundError(f"Missing STRING interaction file: {string_path}")
        gene_string = _load_interaction_tensor(
            string_path,
            source_col="regulator",
            target_col="target",
            value_col="weight",
            pert_gene_to_idx=pert_gene_to_idx,
            gene_to_idx=gene_to_idx,
            cache_root=dataset_root / "dataset" / "interaction_cache",
        )
        max_abs = gene_string.abs().max().item()
        if max_abs > 0:
            gene_string = gene_string / max_abs
        gene_embs_list.append(gene_string)

    if use_pcnet_rw:
        if not pcnet_graph_path:
            raise ValueError("use_pcnet_rw=True requires pcnet_graph_path")
        gene_embs_list.append(
            _build_pcnet_random_walk_tensor(
                graph_path=pcnet_graph_path,
                dataset_name=dataset_name,
                cache_root=dataset_root / "dataset" / "pcnet_cache",
                pert_genes=pert_genes,
                gene_to_idx=gene_to_idx,
                walk_steps=pcnet_walk_steps,
                restart_prob=pcnet_restart_prob,
            )
        )

    de_genes = _build_de_gene_masks(adata, list(feature_ids))
    train_bank_conditions = [
        str(condition)
        for condition in train_adata.obs["condition"].astype(str).unique()
        if not condition_is_control(str(condition))
    ]
    bank_gene_pert_idx = None
    bank_gene_pert_mask = None
    if train_bank_conditions:
        bank_gene_pert_idx, bank_gene_pert_mask = pad_condition_gene_indices(
            [condition_gene_idx[condition] for condition in train_bank_conditions]
        )

    train_ctrl = train_adata[train_adata.obs["condition"].astype(str) == "ctrl"]
    train_ctrl_mean = torch.tensor(_adata_mean_vector(train_ctrl), dtype=torch.float32) if train_ctrl.n_obs > 0 else None

    bank_deltas = None
    if train_bank_conditions:
        if train_ctrl_mean is None:
            raise ValueError("At least one ctrl cell is required to build retrieval bank deltas")
        ctrl_np = train_ctrl_mean.numpy()
        bank_deltas = torch.tensor(
            np.stack(
                [
                    _adata_mean_vector(train_adata[train_adata.obs["condition"].astype(str) == condition]) - ctrl_np
                    for condition in train_bank_conditions
                ],
                axis=0,
            ),
            dtype=torch.float32,
        )

    return MultiGeneOTGenePertArtifacts(
        modules=modules,
        gene_embs_list=gene_embs_list,
        train_loader=_build_loader(
            get_data=get_data,
            split_adata=train_adata,
            condition_gene_idx=condition_gene_idx,
            de_genes=de_genes,
            batch_size=batch_size,
        ),
        val_loader=_build_loader(
            get_data=get_data,
            split_adata=val_adata,
            condition_gene_idx=condition_gene_idx,
            de_genes=de_genes,
            batch_size=batch_size,
        ),
        test_loader=_build_loader(
            get_data=get_data,
            split_adata=test_adata,
            condition_gene_idx=condition_gene_idx,
            de_genes=de_genes,
            batch_size=None,
        ),
        use_go=use_go,
        use_string=use_string,
        train_ctrl_mean=train_ctrl_mean,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_gene_pert_mask=bank_gene_pert_mask,
        bank_deltas=bank_deltas,
        bank_condition_names=train_bank_conditions if train_bank_conditions else None,
        bank_condition_gene_sets=[condition_gene_set(condition) for condition in train_bank_conditions]
        if train_bank_conditions
        else None,
        condition_gene_idx=condition_gene_idx,
        pert_gene_to_idx=pert_gene_to_idx,
    )
