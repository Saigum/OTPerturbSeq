from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

import torch


def parse_condition_genes(condition: str, *, ctrl_tokens: Iterable[str] = ("ctrl",)) -> list[str]:
    """Return non-control genes from a perturbation condition such as ``A+B``."""
    ctrl_set = {token.lower() for token in ctrl_tokens}
    genes: list[str] = []
    for part in str(condition).split("+"):
        gene = part.strip()
        if gene and gene.lower() not in ctrl_set:
            genes.append(gene)
    return genes


def condition_is_control(condition: str) -> bool:
    return len(parse_condition_genes(condition)) == 0


def condition_gene_set(condition: str) -> frozenset[str]:
    return frozenset(parse_condition_genes(condition))


def condition_to_key(condition: str) -> str:
    genes = parse_condition_genes(condition)
    if not genes:
        return "ctrl"
    return "+".join(sorted(genes))


def build_condition_gene_idx_map(
    conditions: Iterable[str],
    pert_gene_to_idx: dict[str, int],
    *,
    strict: bool = True,
) -> dict[str, list[int]]:
    condition_to_indices: dict[str, list[int]] = {}
    missing: dict[str, list[str]] = {}
    for condition in conditions:
        genes = parse_condition_genes(condition)
        if not genes:
            continue
        indices: list[int] = []
        for gene in genes:
            if gene in pert_gene_to_idx:
                indices.append(int(pert_gene_to_idx[gene]))
            else:
                missing.setdefault(str(condition), []).append(gene)
        if indices:
            condition_to_indices[str(condition)] = indices

    if strict and missing:
        preview = {condition: genes[:5] for condition, genes in list(missing.items())[:5]}
        raise ValueError(f"Missing perturbation genes from embedding index: {preview}")
    return condition_to_indices


def pad_condition_gene_indices(
    condition_gene_indices: Iterable[Iterable[int]],
    *,
    pad_value: int = -1,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [list(map(int, indices)) for indices in condition_gene_indices]
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        return (
            torch.empty((len(rows), 0), dtype=torch.long, device=device),
            torch.empty((len(rows), 0), dtype=torch.bool, device=device),
        )

    idx = torch.full((len(rows), width), pad_value, dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for row_idx, row in enumerate(rows):
        if not row:
            continue
        values = torch.tensor(row, dtype=torch.long, device=device)
        idx[row_idx, : len(row)] = values
        mask[row_idx, : len(row)] = True
    return idx, mask
