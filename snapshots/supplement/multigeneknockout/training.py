from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import torch

from finnish_model import _build_bank_valid_mask as _single_gene_bank_valid_mask
from finnish_model import _model_forward as _repo_model_forward
from finnish_model import train_ot_gene_pert_model as _repo_train_ot_gene_pert_model

from .perturbations import condition_gene_set, condition_to_key


def build_multigene_bank_valid_mask(
    *,
    current_condition_name: Optional[str],
    bank_condition_names: Optional[list[str]],
    bank_condition_gene_sets: Optional[list[frozenset[str]]],
    device: torch.device,
    exclude_same_condition: bool = True,
    exclude_overlapping_genes: bool = False,
) -> Optional[torch.Tensor]:
    if not exclude_overlapping_genes:
        return _single_gene_bank_valid_mask(
            current_condition_name=current_condition_name,
            bank_condition_names=bank_condition_names,
            bank_primary_pert_names=None,
            device=device,
        )

    if current_condition_name is None or not bank_condition_names:
        return None
    current_set = condition_gene_set(current_condition_name)
    valid_mask = torch.ones(len(bank_condition_names), dtype=torch.bool, device=device)
    excluded = False
    for idx, bank_condition in enumerate(bank_condition_names):
        same_condition = exclude_same_condition and str(bank_condition) == str(current_condition_name)
        overlaps = bool(current_set and bank_condition_gene_sets and current_set.intersection(bank_condition_gene_sets[idx]))
        if same_condition or overlaps:
            valid_mask[idx] = False
            excluded = True
    return valid_mask if excluded else None


def model_forward_multigene(
    model: torch.nn.Module,
    x: torch.Tensor,
    gene_embs: list[torch.Tensor],
    gene_pert_idx,
    *,
    bank_gene_pert_idx: Optional[torch.Tensor] = None,
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
    bank_deltas: Optional[torch.Tensor] = None,
    bank_valid_mask: Optional[torch.Tensor] = None,
    return_aux: bool = False,
):
    if not getattr(model, "uses_perturbation_bank", False):
        return _repo_model_forward(
            model,
            x,
            gene_embs,
            gene_pert_idx,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
            return_aux=return_aux,
        )

    return model(
        x,
        gene_embs,
        gene_pert_idx,
        bank_gene_pert_idx=bank_gene_pert_idx,
        bank_deltas=bank_deltas,
        bank_valid_mask=bank_valid_mask,
        return_aux=return_aux,
    )


def train_multigene_ot_gene_pert_model(
    artifacts,
    model: torch.nn.Module,
    *,
    train_loader: Any,
    val_loader: Any,
    gene_embs: list[torch.Tensor],
    device: torch.device,
    exclude_overlapping_bank_genes: bool = False,
    **kwargs,
):
    """Train a multi-gene retrieval model with the repository OTGenePert trainer.

    The existing trainer already works with the padded multi-gene bank because
    the model classes in this package override retrieval-key encoding. Exact
    self-condition exclusion is preserved through ``bank_condition_names``.
    Overlap-based exclusion is exposed for inference helpers, but full training
    support would require copying the whole trainer loop because the repository
    trainer owns bank-mask construction internally.
    """
    if exclude_overlapping_bank_genes:
        raise NotImplementedError(
            "exclude_overlapping_bank_genes=True is available for inference via "
            "collect_multigene_ot_gene_pert_predictions, but the repository trainer "
            "only supports exact-condition bank exclusion."
        )
    return _repo_train_ot_gene_pert_model(
        artifacts,
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        gene_embs=gene_embs,
        device=device,
        **kwargs,
    )


@torch.no_grad()
def collect_multigene_ot_gene_pert_predictions(
    model: torch.nn.Module,
    *,
    test_loader: Any,
    gene_embs: list[torch.Tensor],
    device: torch.device,
    bank_gene_pert_idx: Optional[torch.Tensor] = None,
    bank_gene_pert_mask: Optional[torch.Tensor] = None,
    bank_deltas: Optional[torch.Tensor] = None,
    bank_condition_names: Optional[list[str]] = None,
    bank_condition_gene_sets: Optional[list[frozenset[str]]] = None,
    apply_inference_bank_exclusion: bool = False,
    exclude_overlapping_bank_genes: bool = False,
) -> tuple[defaultdict[str, list[torch.Tensor]], dict[str, str]]:
    model.eval()
    model = model.to(device)
    gene_embs = [embedding.to(device) for embedding in gene_embs]
    bank_gene_pert_idx = bank_gene_pert_idx.to(device) if bank_gene_pert_idx is not None else None
    bank_gene_pert_mask = bank_gene_pert_mask.to(device) if bank_gene_pert_mask is not None else None
    bank_deltas = bank_deltas.to(device) if bank_deltas is not None else None

    predictions: defaultdict[str, list[torch.Tensor]] = defaultdict(list)
    idx2condition: dict[str, str] = {}
    for ctrl_x, gene_pert_idx_batch, _, _, pert_name in test_loader:
        condition = str(pert_name)
        ctrl_x = ctrl_x.to(device)
        bank_valid_mask = None
        if apply_inference_bank_exclusion:
            bank_valid_mask = build_multigene_bank_valid_mask(
                current_condition_name=condition,
                bank_condition_names=bank_condition_names,
                bank_condition_gene_sets=bank_condition_gene_sets,
                device=device,
                exclude_overlapping_genes=exclude_overlapping_bank_genes,
            )
        pred = model_forward_multigene(
            model,
            ctrl_x,
            gene_embs,
            gene_pert_idx_batch,
            bank_gene_pert_idx=bank_gene_pert_idx,
            bank_gene_pert_mask=bank_gene_pert_mask,
            bank_deltas=bank_deltas,
            bank_valid_mask=bank_valid_mask,
        )
        condition_key = condition_to_key(condition)
        idx2condition[condition_key] = condition
        for pred_sample in pred.detach().cpu():
            predictions[condition_key].append(pred_sample)
    return predictions, idx2condition
