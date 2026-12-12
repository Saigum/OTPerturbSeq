"""Multi-gene knockout support for retrieval-style OTGenePert models."""

from .data import MultiGeneOTGenePertArtifacts, prepare_multigene_ot_gene_pert_data
from .perturbations import (
    build_condition_gene_idx_map,
    condition_gene_set,
    condition_is_control,
    condition_to_key,
    parse_condition_genes,
    pad_condition_gene_indices,
)
from .retrieval_models import (
    MultiGeneRetrievalComposedDeltaModel,
    MultiGeneRetrievalGraphMixedPriorSourcewiseLowRankModel,
    MultiGeneRetrievalNoPriorSourcewiseLowRankModel,
    MultiGeneRetrievalOnlyDeltaModel,
    MultiGeneRetrievalPriorSourcewiseLowRankModel,
    MultiGeneRetrievalUniformFusionSourcewiseLowRankModel,
    build_multigene_ot_gene_pert_model,
    build_multigene_retrieval_model,
)
from .training import (
    build_multigene_bank_valid_mask,
    collect_multigene_ot_gene_pert_predictions,
    model_forward_multigene,
    train_multigene_ot_gene_pert_model,
)

__all__ = [
    "MultiGeneOTGenePertArtifacts",
    "prepare_multigene_ot_gene_pert_data",
    "build_condition_gene_idx_map",
    "condition_gene_set",
    "condition_is_control",
    "condition_to_key",
    "parse_condition_genes",
    "pad_condition_gene_indices",
    "MultiGeneRetrievalComposedDeltaModel",
    "MultiGeneRetrievalGraphMixedPriorSourcewiseLowRankModel",
    "MultiGeneRetrievalNoPriorSourcewiseLowRankModel",
    "MultiGeneRetrievalOnlyDeltaModel",
    "MultiGeneRetrievalPriorSourcewiseLowRankModel",
    "MultiGeneRetrievalUniformFusionSourcewiseLowRankModel",
    "build_multigene_ot_gene_pert_model",
    "build_multigene_retrieval_model",
    "build_multigene_bank_valid_mask",
    "collect_multigene_ot_gene_pert_predictions",
    "model_forward_multigene",
    "train_multigene_ot_gene_pert_model",
]
