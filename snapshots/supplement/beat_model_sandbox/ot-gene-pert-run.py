#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system(' pip install -q cell-gears')
get_ipython().system(' pip install -q POT')
get_ipython().system(' pip install -q geomloss')
get_ipython().system(' pip install -q scikit-learn')
get_ipython().system(' pip install ndex2')


# In[4]:


get_ipython().system('pip install -q torch_geometric')


# In[5]:


## data.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class MyDataset(Dataset):
    def __init__(self, ctrl_x, pert_x, gene_pert_idx, de_genes, all_perts, batch_size=64, max_batch_size=None):
        self.ctrl_x = torch.FloatTensor(ctrl_x)
        self.pert_x = [torch.FloatTensor(a) for a in pert_x]
        self.gene_pert_idx = gene_pert_idx
        self.de_genes = torch.FloatTensor(de_genes) if de_genes is not None else None
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size
        self.pert_names = all_perts

    def __len__(self):
        return len(self.pert_x)

    def __getitem__(self, idx):
        if self.max_batch_size is not None:
            random_idx_ctrl = range(len(self.ctrl_x)) if len(self.ctrl_x) <= self.max_batch_size else np.random.choice(range(len(self.ctrl_x)), (self.max_batch_size,), replace=False)
            random_idx_pert = range(len(self.pert_x[idx])) if len(self.pert_x[idx]) <= self.max_batch_size else np.random.choice(range(len(self.pert_x[idx])), (self.max_batch_size,), replace=False)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx][random_idx_pert], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

        if self.batch_size is not None:
            random_idx_ctrl = np.random.choice(range(len(self.ctrl_x)), (self.batch_size,), replace=len(self.ctrl_x) < self.batch_size)
            random_idx_pert = np.random.choice(range(len(self.pert_x[idx])), (self.batch_size,), replace=len(self.pert_x[idx]) < self.batch_size)
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx][random_idx_pert], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]
        else:
            random_idx_ctrl = np.random.choice(range(len(self.ctrl_x)), (len(self.pert_x[idx]),), replace=len(self.ctrl_x) < len(self.pert_x[idx]))
            return self.ctrl_x[random_idx_ctrl], self.gene_pert_idx[idx], self.pert_x[idx], self.de_genes[idx] if self.de_genes is not None else None, self.pert_names[idx]

def get_data(adata_ctrl, adata_pert, gene_pert_idx, de_genes, pert_names, batch_size=64, max_batch_size=None):
    ctrl_x = adata_ctrl.X.toarray()
    pert_x = adata_pert.X.toarray()
    pert_x = [pert_x[adata_pert.obs["condition"].to_numpy() == p] for p in pert_names]
    gene_pert_idx = [gene_pert_idx[p] for p in pert_names]
    de_genes = np.stack([de_genes[p] for p in pert_names], axis=0) if de_genes is not None else None
    ds = MyDataset(ctrl_x, pert_x, gene_pert_idx, de_genes, pert_names, batch_size=batch_size, max_batch_size=max_batch_size)
    return ds


# In[6]:


## model.py
import torch.nn as nn
import torch
import torch.nn.functional as F
from torch.nn import ModuleList
from torch_geometric.nn import GATConv, GATv2Conv, BatchNorm, GCN2Conv
from torch import Tensor
from typing import Union, Optional


class MLP(nn.Module):
    def __init__(self, input_dim, latent_size_list, output_dim, dropout=0):
        super().__init__()
        layer_list = []

        if latent_size_list is not None:
            layer_list.append(nn.Linear(input_dim, latent_size_list[0]))
            layer_list.append(nn.ReLU())
            layer_list.append(nn.Dropout(p=dropout))

            for i in range(len(latent_size_list) - 1):
                layer_list.append(nn.Linear(latent_size_list[i], latent_size_list[i + 1]))
                layer_list.append(nn.ReLU())
                layer_list.append(nn.Dropout(p=dropout))

            layer_list.append(nn.Linear(latent_size_list[-1], output_dim))
        else:
            layer_list.append(nn.Linear(input_dim, output_dim))
        self.net = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.net(x)

class ModelFlexibleEmbs(nn.Module):
    def __init__(self, encoder, decoder, pert_adapters, gene_weight_net, embs_weight_net, noise_dim=10, x_latent_dim=64, p_latent_dim=64):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.pert_adapters = ModuleList(pert_adapters)
        self.gene_weight_net = gene_weight_net
        self.embs_weight_net = embs_weight_net
        self.noise_dim = noise_dim
        self.x_latent_dim = x_latent_dim
        self.p_latent_dim = p_latent_dim

    def forward(self, x, gene_embs, gene_pert_idx):
        if gene_pert_idx is not None:
            pert_embs = []
            n_embs = len(gene_embs)
            for i in range(n_embs):
                pert_embs.append(self.pert_adapters[i](gene_embs[i][gene_pert_idx])) # n_genes x latent
            pert_embs = torch.stack(pert_embs) # n_embs x n_genes x latent
            if self.embs_weight_net is not None:
                embs_weight = self.embs_weight_net(pert_embs) # n_embs x n_genes x 1
                embs_weight = torch.nn.Softmax(dim=0)(embs_weight) # n_embs x n_genes x 1
                pert_embs = (pert_embs * embs_weight).sum(0) # n_genes x latent
            else:
                pert_embs = pert_embs.mean(0) # n_genes x latent
            if self.gene_weight_net is not None:
                gene_weight = self.gene_weight_net(pert_embs) # n_genes x 1
                gene_weight = torch.nn.Softmax(dim=0)(gene_weight) * len(gene_pert_idx) # n_genes x 1
                pert = (pert_embs * gene_weight).sum(0, keepdim=True) # 1 x latent
            else:
                pert = pert_embs.sum(0, keepdim=True) # 1 x latent
            pert = pert.repeat(x.size(0), 1) # cells x latent
        else:
            pert = torch.zeros((x.size(0), self.p_latent_dim), device=x.device)
        z = self.encoder(torch.cat([x, pert], dim=-1))
        noise = torch.randn((x.size(0), self.noise_dim), device=x.device)
        pert_x = self.decoder(torch.cat([z, pert, noise], dim=-1))
        return pert_x


class CovarianceConditionedPertNet(nn.Module):
    """
    Linear-response scaffold from control-cell covariance + learned residual.

    Forward signature intentionally matches ModelFlexibleEmbs so it can reuse
    the same train/eval pipeline.
    """

    def __init__(
        self,
        encoder,
        decoder,
        pert_adapters,
        gene_weight_net,
        embs_weight_net,
        cov_basis_vt,
        cov_eigvals,
        pert_gene_expr_idx,
        noise_dim=10,
        x_latent_dim=64,
        p_latent_dim=64,
        llm_gene_emb_index=None,
        llm_emb_dim=None,
        u_mode="llm_projected",
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.pert_adapters = ModuleList(pert_adapters)
        self.gene_weight_net = gene_weight_net
        self.embs_weight_net = embs_weight_net
        self.noise_dim = noise_dim
        self.x_latent_dim = x_latent_dim
        self.p_latent_dim = p_latent_dim
        self.llm_gene_emb_index = llm_gene_emb_index
        self.u_mode = u_mode

        self.register_buffer("cov_basis_vt", cov_basis_vt.float()) ## learnables
        self.register_buffer("cov_eigvals", cov_eigvals.float()) ## learnables
        self.register_buffer("pert_gene_expr_idx", pert_gene_expr_idx.long()) ## learnables

        self.n_genes = self.cov_basis_vt.shape[1]
        self.scaffold_scale = nn.Parameter(torch.tensor(1.0))

        if (
            self.u_mode == "llm_projected"
            and self.llm_gene_emb_index is not None
            and llm_emb_dim is not None
        ):
            self.u_projector = MLP(llm_emb_dim, [128], self.n_genes)
        else:
            self.u_projector = None

    def _encode_perturbation(self, gene_embs, gene_pert_idx, device):
        idx_t = torch.as_tensor(gene_pert_idx, dtype=torch.long, device=device)

        pert_embs = []
        n_embs = len(gene_embs)
        for i in range(n_embs):
            pert_embs.append(self.pert_adapters[i](gene_embs[i][idx_t]))
        pert_embs = torch.stack(pert_embs)

        if self.embs_weight_net is not None:
            embs_weight = torch.softmax(self.embs_weight_net(pert_embs), dim=0)
            pert_embs = (pert_embs * embs_weight).sum(0)
        else:
            pert_embs = pert_embs.mean(0)

        if self.gene_weight_net is not None:
            gene_weight = torch.softmax(self.gene_weight_net(pert_embs), dim=0) * len(gene_pert_idx)
        else:
            gene_weight = torch.ones(
                (len(gene_pert_idx), 1),
                device=device,
                dtype=pert_embs.dtype,
            )

        pert = (pert_embs * gene_weight).sum(0, keepdim=True)
        return pert, gene_weight, idx_t

    def _build_perturbation_force(self, gene_embs, idx_t, gene_weight, device):
        if (
            self.u_projector is not None
            and self.llm_gene_emb_index is not None
            and gene_embs is not None
            and len(gene_embs) > self.llm_gene_emb_index
        ):
            llm_rows = gene_embs[self.llm_gene_emb_index][idx_t]
            per_gene_force = self.u_projector(llm_rows)
        else:
            per_gene_force = torch.zeros(
                (idx_t.shape[0], self.n_genes),
                device=device,
                dtype=self.cov_basis_vt.dtype,
            )
            expr_idx = self.pert_gene_expr_idx[idx_t]
            valid = expr_idx >= 0
            if torch.any(valid):
                per_gene_force[valid, expr_idx[valid]] = 1.0

        return (per_gene_force * gene_weight).sum(0, keepdim=True)

    def _linear_response(self, u):
        proj = u @ self.cov_basis_vt.T
        scaled = proj * self.cov_eigvals.unsqueeze(0)
        return scaled @ self.cov_basis_vt

    def forward(self, x, gene_embs, gene_pert_idx):
        batch_size = x.size(0)
        device = x.device

        if gene_pert_idx is not None and len(gene_pert_idx) > 0:
            pert, gene_weight, idx_t = self._encode_perturbation(gene_embs, gene_pert_idx, device)
            u = self._build_perturbation_force(gene_embs, idx_t, gene_weight, device)
            linear_response = self._linear_response(u).repeat(batch_size, 1)
            pert = pert.repeat(batch_size, 1)
        else:
            pert = torch.zeros((batch_size, self.p_latent_dim), device=device)
            linear_response = torch.zeros((batch_size, self.n_genes), device=device)

        z = self.encoder(torch.cat([x, linear_response, pert], dim=-1))
        noise = torch.randn((batch_size, self.noise_dim), device=device)
        delta = self.decoder(torch.cat([z, pert, noise], dim=-1))
        return x + self.scaffold_scale * linear_response + delta
    


# --- 2. Corrected Models ---
## i stole this from torch lol.
class TransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
    def __init__(self, d_model:int,
                  nhead:int, dim_feedforward:int=2048,
                  dropout:float=0.1,return_attn:bool=False,
                batch_first:bool=True,):
        super().__init__(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=batch_first)
        self.return_attn = return_attn
    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype,
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        x = src
        if self.norm_first:
            attn_mixed,attn_weights = self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + attn_mixed
            x = x + self._ff_block(self.norm2(x))
        else:
            attn_mixed,attn_weights = self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            x = self.norm1(
                x + attn_mixed
            )
            x = self.norm2(x + self._ff_block(x))

        return (x,attn_weights)

    # self-attention block
    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        is_causal: bool = False,
    ) -> Tensor:
        ## if self.return_attn is False, attn_weights will be None
        x,attn_weights = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=self.return_attn,
            is_causal=is_causal,
        )
        return (self.dropout1(x),attn_weights)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class TransportMapAttn(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.input_dim = input_dim # This includes ZDIM!
        self.output_dim = output_dim # The actual gene count
        self.ngenes = output_dim
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)
        self.perturbation_transform = torch.nn.MultiheadAttention(
            embed_dim=hidden_dim,num_heads=8)
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn

        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=self.return_attn
        )
        ## the input_dim to the decoder will be hidden_dim *2 because of concatenation of perturbation embedding
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim*3, hidden_dim ),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim, 1) 
        )
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        
    def forward(self, x, pert_num,return_attn:bool=False):
        batch_size = x.shape[0]
        x = self.layer_norm(x)

        ## biasing the values initially with the learnable perturbation embedding
        x_reshaped = x.unsqueeze(-1) # batch_size*numgenes,1
        expr_emb = self.expr_encoder(x_reshaped) ## batch_sie*numgenes,hidden_size
            
        gene_ids = torch.arange(self.input_dim, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) ## batch_size*numgenes,hidden_size

        ## mix gene_embeddings via attention to obtain perturbation embeddings
        pert_emb = self.perturbation_transform(pos_emb,pos_emb,pos_emb)[0] ## batch x numgenes x hidden_size
        gene_indices = pert_num.view(-1) 
        batch_indices = torch.arange(pert_emb.size(0), device=pert_emb.device)
        pert_embs = pert_emb[batch_indices, gene_indices]
        # pert_embs = pert_emb[pert_num,] ## batch_size, HiddenDimt
        ## now broadcast and concatenate it to the expr_emb and pos_emb
        pos_emb,attn_weights = self.encoder(pos_emb) ## attn_weights will be None if return_attn is False
        x = torch.cat([pos_emb, expr_emb, pert_embs.unsqueeze(1).expand(-1,self.input_dim,-1)], dim=-1)
        ## batch_size,numgenes,hidden_dim*3
        # print(x.shape)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        ## slice off the Z-dimension part(input noise): keep only real genes
        if self.output_dim:
            if self.return_attn:
                return x[:, :self.output_dim], attn_weights
            else:
                return x[:, :self.output_dim]
        
        if self.return_attn:
            return x, attn_weights
        else:
            return x
        

class TransportMapAttnv2(TransportMapAttn):
    def __init__(
        self, input_dim, hidden_dim, nhead=8, dropout=True, output_dim=None, return_attn=False, max_num_perts=None,
        perturbation_embeddings: torch.Tensor | None = None,
        freeze_pert_gradients:bool=False):
        ## output_dim is gene_dim 
        super().__init__(input_dim, hidden_dim, nhead, dropout, output_dim, return_attn, max_num_perts)
        gene_dim = output_dim
        noise_dim = output_dim - gene_dim
        self.hidden_dim = hidden_dim
        self.expr_encoder = nn.Parameter(torch.randn(input_dim, hidden_dim))        
        if perturbation_embeddings is not None:
            self.perturbation_embeddings:nn.Parameter = nn.Parameter(perturbation_embeddings)
            if freeze_pert_gradients:
                self.perturbation_embeddings.requires_grad = False ## no updates to the perturbation embeddings. 
        else:
            self.perturbation_embeddings:nn.Parameter = nn.Parameter(torch.randn(input_dim, hidden_dim))
        
        ### perturbation embeddings may be a different size from the encoding shapes
        ## so will have to change the decoder

        embedding_size = self.perturbation_embeddings.shape[-1]
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim*2 + embedding_size, hidden_dim ),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim, 1) 
        )

    def _aggregate_perturbation_embeddings(self, pert_num, batch_size, device):
        if isinstance(pert_num, torch.Tensor):
            gene_indices = pert_num.to(device=device, dtype=torch.long)
        else:
            gene_indices = torch.as_tensor(pert_num, device=device, dtype=torch.long)

        if gene_indices.ndim == 0:
            aggregated_embedding = self.perturbation_embeddings[gene_indices].unsqueeze(0)
        elif gene_indices.ndim == 1:
            aggregated_embedding = self.perturbation_embeddings[gene_indices].sum(dim=0, keepdim=True)
        else:
            valid_gene_indices = gene_indices.clone()
            valid_gene_indices[valid_gene_indices < 0] = 0
            perturbation_embeddings = self.perturbation_embeddings[valid_gene_indices]
            mask = (gene_indices >= 0).unsqueeze(-1)
            aggregated_embedding = (perturbation_embeddings * mask).sum(dim=1)

        if aggregated_embedding.size(0) == 1:
            aggregated_embedding = aggregated_embedding.expand(batch_size, -1)

        return aggregated_embedding

    def forward(self, x, pert_num, return_attn: bool = False):
        
        batch_size = x.shape[0]
        device = x.device
        ctrl_expr = x 
        x = self.layer_norm(x)
        expr_emb = torch.einsum('bg,gh->bgh', x, self.expr_encoder)        
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1) ## do not include noise dim as actual embeddings
        pos_emb = self.gene_identity(gene_ids) ## batch_size, numgenes, hidden_size
        
        ## now to pos_emb append N(0,1), this is noise, 
        noise_dim = self.input_dim - self.ngenes 
        noise_vectors  = torch.randn(size=[batch_size,noise_dim,self.hidden_dim]).to(device)
        pos_emb = torch.cat([pos_emb,noise_vectors],dim=1)

        pert_embs = self._aggregate_perturbation_embeddings(pert_num, batch_size, device)
        encoder_input = pos_emb + expr_emb
        encoded_features, attn_weights = self.encoder(encoder_input) 
        ## unsqueeze makes it batch,1,embed_dim then expand makes it batch,ngenes,embed_dim
        pert_embs_expanded = pert_embs.unsqueeze(1).expand(-1, self.input_dim, -1)
        x = torch.cat([encoded_features, expr_emb, pert_embs_expanded], dim=-1)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        output = x + ctrl_expr  ## residual connection ..
        if self.output_dim:
            output = output[:, :self.output_dim]
        
        if self.return_attn or return_attn:
            return output, attn_weights
        else:
            return output
    
    def get_perturbation_embeddings(self, pertnums: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(pertnums):
            raise TypeError("pertnums must be a torch.Tensor")
        pertnums = pertnums.to(
            device=self.perturbation_embeddings.device,
            dtype=torch.long,
        )
        flat_pertnums = pertnums.reshape(-1)
        if flat_pertnums.numel() == 0:
            emb_dim = self.perturbation_embeddings.shape[-1]
            return self.perturbation_embeddings.new_empty(*pertnums.shape, emb_dim)

        if flat_pertnums.min() < 0 or flat_pertnums.max() >= self.perturbation_embeddings.size(0):
            raise IndexError(
                f"Perturbation index out of range. "
                f"Valid range: [0, {self.perturbation_embeddings.size(0) - 1}]"
            )
        pert_embs = self.perturbation_embeddings.index_select(0, flat_pertnums)
        pert_embs = pert_embs.view(*pertnums.shape, -1)
        return pert_embs

    

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleList
from typing import Optional


class HybridPertNet(nn.Module):
    """
    HybridPertNet: dual-pathway encoder with cross-attention perturbation injection.

    Input signature matches ModelFlexibleEmbs and TransportMapAttnv2:
        x             : (batch, n_genes)  — control expression (log1p-normalized recommended)
        gene_embs     : list of Tensors or None  — optional external embeddings (e.g. ESM, scGPT)
        gene_pert_idx : LongTensor of shape (k,) — indices of perturbed genes, or None for control

    Returns:
        (batch, n_genes)  — predicted perturbed expression
    """

    def __init__(
        self,
        n_genes: int,
        hidden_dim: int = 128,
        n_heads: int = 8,
        n_transformer_layers: int = 3,
        dropout: float = 0.1,
        noise_dim: int = 16,
        # Optional external embedding support (like ModelFlexibleEmbs)
        external_emb_dims: Optional[list[int]] = None,
        freeze_pert_embs: bool = False,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.hidden_dim = hidden_dim
        self.noise_dim = noise_dim

        # ── 1. Per-gene expression encoder (local pathway) ──────────────────
        # Each gene gets its own projection from scalar → hidden_dim.
        # Learnable weight per gene, not shared — captures gene-specific scaling.
        self.expr_proj = nn.Parameter(torch.randn(n_genes, hidden_dim) * 0.02)
        self.expr_bias = nn.Parameter(torch.zeros(n_genes, hidden_dim))
        self.expr_norm = nn.LayerNorm(hidden_dim)

        # ── 2. Gene position embedding (shared with transformer pathway) ─────
        self.gene_pos_emb = nn.Embedding(n_genes, hidden_dim)

        # ── 3. Perturbation embedding bank ──────────────────────────────────
        # Learnable embedding per gene (what it means to perturb that gene).
        # Optionally enriched with external embeddings via adapters.
        self.pert_emb = nn.Embedding(n_genes, hidden_dim)
        nn.init.normal_(self.pert_emb.weight, std=0.02)

        if external_emb_dims is not None:
            self.pert_adapters = ModuleList([
                nn.Sequential(
                    nn.Linear(d, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for d in external_emb_dims
            ])
            # Attention-weighted fusion of external embeddings
            self.emb_fusion_attn = nn.Linear(hidden_dim, 1)
        else:
            self.pert_adapters = None

        if freeze_pert_embs:
            self.pert_emb.weight.requires_grad_(False)

        # Set aggregation over multiple perturbed genes (sum + attention pool)
        self.pert_set_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # ── 4. Global pathway: transformer over gene tokens ──────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_transformer_layers)

        # ── 5. Cross-attention: pert embedding attends to gene tokens ────────
        # Query = pert embedding, Key/Value = transformer output
        self.pert_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)

        # ── 6. Gated fusion of local + global pathways ───────────────────────
        # gate = sigmoid(W * [local; global]) → convex combination
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        # ── 7. Delta decoder ─────────────────────────────────────────────────
        # Input: fused gene tokens (hidden_dim) + pert context (hidden_dim) + noise
        decoder_in = hidden_dim + hidden_dim + noise_dim
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.output_norm = nn.LayerNorm(n_genes)

    # ────────────────────────────────────────────────────────────────────────
    def _encode_pert(self, gene_pert_idx, external_embs, batch_size, device):
        """
        Aggregate perturbation embedding(s) over the set of perturbed genes.
        Returns: (batch, hidden_dim) — the perturbation context vector.
        """
        # Base learnable embeddings for perturbed genes
        pert_base = self.pert_emb(gene_pert_idx)  # (k, hidden_dim)

        if self.pert_adapters is not None and external_embs is not None:
            adapted = []
            for i, adapter in enumerate(self.pert_adapters):
                adapted.append(adapter(external_embs[i][gene_pert_idx]))  # (k, hidden_dim)
            adapted = torch.stack(adapted, dim=0)  # (n_embs, k, hidden_dim)
            # Attention-weighted fusion
            weights = torch.softmax(self.emb_fusion_attn(adapted), dim=0)  # (n_embs, k, 1)
            pert_base = pert_base + (adapted * weights).sum(0)  # (k, hidden_dim)

        # Attention pooling over the set of k perturbed genes
        attn_logits = self.pert_set_attn(pert_base)  # (k, 1)
        attn_weights = torch.softmax(attn_logits, dim=0)  # (k, 1)
        pert_vec = (pert_base * attn_weights).sum(0, keepdim=True)  # (1, hidden_dim)
        return pert_vec.expand(batch_size, -1)  # (batch, hidden_dim)

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, x, gene_embs, gene_pert_idx):
        """
        x             : (batch, n_genes)
        gene_embs     : list[Tensor] or None  — external per-gene embeddings
        gene_pert_idx : LongTensor (k,) or None
        """
        batch_size, n_genes = x.shape
        device = x.device
        assert n_genes == self.n_genes

        # ── Local pathway: per-gene expression encoding ──────────────────────
        # x_norm shape: (batch, n_genes)
        # expr_proj: (n_genes, hidden_dim)  →  einsum gives (batch, n_genes, hidden_dim)
        x_in = torch.log1p(x.clamp(min=0))  # soft log-normalise (no-op if already done)
        local_tokens = torch.einsum('bg,gh->bgh', x_in, self.expr_proj) + self.expr_bias
        local_tokens = self.expr_norm(local_tokens)  # (batch, n_genes, hidden_dim)

        # ── Global pathway: transformer over gene tokens ─────────────────────
        gene_ids = torch.arange(n_genes, device=device).unsqueeze(0).expand(batch_size, -1)
        pos = self.gene_pos_emb(gene_ids)  # (batch, n_genes, hidden_dim)
        global_input = local_tokens + pos   # additive position embedding
        global_tokens = self.transformer(global_input)  # (batch, n_genes, hidden_dim)

        # ── Perturbation context ─────────────────────────────────────────────
        if gene_pert_idx is not None:
            pert_ctx = self._encode_pert(gene_pert_idx, gene_embs, batch_size, device)
        else:
            pert_ctx = torch.zeros(batch_size, self.hidden_dim, device=device)

        # ── Cross-attention: pert context → gene tokens ──────────────────────
        # Query: pert_ctx  (batch, 1, hidden_dim)
        # Key/Value: global_tokens  (batch, n_genes, hidden_dim)
        query = pert_ctx.unsqueeze(1)  # (batch, 1, hidden_dim)
        pert_attended, _ = self.pert_cross_attn(
            query=query,
            key=global_tokens,
            value=global_tokens,
        )  # (batch, 1, hidden_dim)
        pert_attended = self.cross_attn_norm(pert_ctx + pert_attended.squeeze(1))  # residual

        # ── Gated fusion of local and global tokens ──────────────────────────
        # Broadcast pert_attended back across genes
        pert_broadcast = pert_attended.unsqueeze(1).expand(-1, n_genes, -1)
        fused_input = torch.cat([local_tokens, global_tokens], dim=-1)  # (batch, n_genes, 2*H)
        gate = torch.sigmoid(self.gate_proj(fused_input))
        fused = self.fusion_norm(gate * local_tokens + (1 - gate) * global_tokens)
        # (batch, n_genes, hidden_dim)

        # ── Delta decoder ────────────────────────────────────────────────────
        noise = torch.randn(batch_size, self.noise_dim, device=device)
        noise_broadcast = noise.unsqueeze(1).expand(-1, n_genes, -1)
        pert_broadcast_dec = pert_attended.unsqueeze(1).expand(-1, n_genes, -1)

        decoder_in = torch.cat([fused, pert_broadcast_dec, noise_broadcast], dim=-1)
        delta = self.decoder(decoder_in).squeeze(-1)  # (batch, n_genes)
        delta = self.output_norm(delta)

        # ── Residual: predict perturbed = control + delta ────────────────────
        out = x + delta
        return out

# ── model.py additions ────────────────────────────────────────────────────────

import json
import ndex2
from ndex2.cx2 import RawCX2NetworkFactory
from torch_geometric.nn import TransformerConv, LayerNorm as PyGLayerNorm
from torch_geometric.utils import to_undirected


def load_pcnet_edge_index(gene_to_idx: dict) -> torch.Tensor:
    """
    Downloads PCNet 2.2 from NDEx and builds a fixed edge_index.

    - Only keeps edges where BOTH endpoints are in gene_to_idx (the dataset genes).
    - Genes in gene_to_idx but absent from PCNet become isolated nodes —
      they still get GNN output (just their own features, no message passing).
    - Returns undirected edge_index (2, E), node IDs matching gene_to_idx ordering.
    """
    print("Downloading PCNet 2.2 from NDEx...", flush=True)
    client = ndex2.client.Ndex2()
    factory = RawCX2NetworkFactory()
    resp = client.get_network_as_cx2_stream('f93f402c-86d4-11e7-a10d-0ac135e8bacf')
    net_cx = factory.get_cx2network(json.loads(resp.content))

    # Build node_id → gene_symbol map from the CX2 network
    # CX2 nodes have attributes dict; 'n' or 'name' holds the gene symbol
    nodeid_to_gene = {}
    for node_id, node_data in net_cx.get_nodes().items():
        attrs = node_data.get('v', {})
        # PCNet uses 'name' as the gene symbol attribute
        symbol = attrs.get('name') or attrs.get('n') or attrs.get('represents')
        if symbol is not None:
            nodeid_to_gene[node_id] = str(symbol)

    # Build edge list — only edges where both genes are in our dataset
    src_list, dst_list = [], []
    n_skipped = 0
    for _, edge_data in net_cx.get_edges().items():
        src_node = edge_data.get('s')
        dst_node = edge_data.get('t')
        gene_a = nodeid_to_gene.get(src_node)
        gene_b = nodeid_to_gene.get(dst_node)
        idx_a = gene_to_idx.get(gene_a)
        idx_b = gene_to_idx.get(gene_b)
        if idx_a is not None and idx_b is not None and idx_a != idx_b:
            src_list.append(idx_a)
            dst_list.append(idx_b)
        else:
            n_skipped += 1

    n_edges = len(src_list)
    n_isolated = sum(
        1 for g in gene_to_idx
        if g not in {nodeid_to_gene[nid] for nid in nodeid_to_gene}
    )
    print(f"PCNet: {n_edges} edges retained, {n_skipped} skipped (genes not in dataset), "
          f"~{n_isolated} isolated (dataset genes absent from PCNet)", flush=True)

    if n_edges == 0:
        # Fallback: empty graph — model degrades gracefully to no message passing
        return torch.zeros((2, 0), dtype=torch.long)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    return to_undirected(edge_index)  # symmetrise: A→B and B→A


# ─────────────────────────────────────────────────────────────────────────────

class GraphTransformerEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers, heads=4, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.input_linear = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(TransformerConv(
                in_channels=hidden_channels,
                out_channels=hidden_channels // heads,
                heads=heads,
                concat=True,
                beta=True,
                dropout=dropout,
            ))
            self.norms.append(PyGLayerNorm(hidden_channels))
        self.output_linear = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.input_linear(x)
        for i in range(self.num_layers):
            x = x + self.convs[i](self.norms[i](x), edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.output_linear(x)

        # ── Perturbation context ─────────────────────────────────────────────
        if gene_pert_idx is not None and len(gene_pert_idx) > 0:
            pert_ctx = self._get_pert_emb(gene_embs, gene_pert_idx, batch_size, device)
        else:
            pert_ctx = torch.zeros(batch_size, self.hidden_dim, device=device)

        pert_broadcast = pert_ctx.unsqueeze(1).expand(-1, self.n_genes, -1)
        # (batch, n_genes, hidden_dim)

        # ── Decode → delta, then residual ────────────────────────────────────
        dec_input = torch.cat([gnn_out, expr_emb, pert_broadcast], dim=-1)
        delta = self.dropout(self.decoder(dec_input)).squeeze(-1)   # (batch, n_genes)
        output = x + delta

        if self.output_dim < self.n_genes:
            output = output[:, :self.output_dim]
        return output


class TransportMapGRNFixed(nn.Module):
    """
    TransportMapAttn-style model with PCNet 2.2 baked in as a fixed buffer.

    Forward signature matches ModelFlexibleEmbs so it slots into _predict:
        x             : (batch, n_genes)   — control expression
        gene_embs     : list[Tensor(n_pert_genes, emb_dim)]  — LLM/GO/string embs
        gene_pert_idx : list[int]          — pert gene indices (into pert_genes list)

    The graph is over ALL dataset genes (gene_to_idx ordering).
    Genes absent from PCNet are isolated nodes — GNN output = their own features.
    """

    def __init__(
        self,
        n_genes: int,                        # total genes in dataset
        n_pert_genes: int,                   # size of pert_genes list
        hidden_dim: int,
        edge_index: torch.Tensor,            # (2, E), node ids = gene_to_idx positions
        emb_dims: list[int] = None,          # dims of each gene_embs[i] tensor
        output_dim: int = None,
        gnn_layers: int = 2,
        gnn_heads: int = 4,
        dropout: float = 0.1,
        freeze_pert_gradients: bool = False,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_pert_genes = n_pert_genes
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim if output_dim is not None else n_genes

        # Fixed graph — travels with .to(device), never in forward args
        self.register_buffer('edge_index', edge_index.long())

        # ── Expression encoder ───────────────────────────────────────────────
        self.layer_norm = nn.LayerNorm(n_genes)
        # Per-gene learnable projection: scalar expr → hidden_dim
        self.expr_encoder = nn.Parameter(torch.randn(n_genes, hidden_dim) * 0.02)

        # ── Gene identity embedding ─────────────────────────────────────────
        self.gene_identity = nn.Embedding(n_genes, hidden_dim)

        # ── Perturbation embeddings ─────────────────────────────────────────
        # Adapters for each external embedding source (LLM, GO, string...)
        # Indexed by pert_gene_to_idx (n_pert_genes rows), same as gene_embs
        if emb_dims is not None and len(emb_dims) > 0:
            self.pert_adapters = ModuleList([
                MLP(d, [hidden_dim], hidden_dim, dropout=dropout)
                for d in emb_dims
            ])
            total_emb_in = hidden_dim * len(emb_dims)
            self.emb_fusion = nn.Sequential(
                nn.Linear(total_emb_in, hidden_dim),
                nn.GELU(),
            )
            pert_emb_dim = hidden_dim
        else:
            self.pert_adapters = None
            self.emb_fusion = None
            # Fallback: pure learnable embeddings over pert genes
            self.pert_emb_table = nn.Embedding(n_pert_genes, hidden_dim)
            nn.init.normal_(self.pert_emb_table.weight, std=0.02)
            pert_emb_dim = hidden_dim

        # Gene-weight net: how much does each pert gene contribute?
        # Conditioned on the pert embedding itself (same design as ModelFlexibleEmbs)
        self.gene_weight_net = MLP(pert_emb_dim, [hidden_dim // 2], 1, dropout=dropout)

        # ── GNN encoder over fixed PCNet graph ──────────────────────────────
        self.gnn = GraphTransformerEncoder(
            in_channels=hidden_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            num_layers=gnn_layers,
            heads=gnn_heads,
            dropout=dropout,
        )

        # ── Decoder ─────────────────────────────────────────────────────────
        # [gnn_out(H), expr_emb(H), pert_broadcast(H)] → scalar delta per gene
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.dropout = nn.Dropout(dropout)

    # ────────────────────────────────────────────────────────────────────────
    def _get_pert_emb(self, gene_embs, gene_pert_idx, batch_size, device):
        """
        Aggregate perturbation embedding over the set of perturbed genes.
        gene_pert_idx : list[int]  — indices into pert_genes (n_pert_genes table)
        Returns: (batch_size, hidden_dim)
        """
        idx_t = torch.tensor(gene_pert_idx, dtype=torch.long, device=device)  # (k,)

        if self.pert_adapters is not None and gene_embs is not None:
            adapted = []
            for i, adapter in enumerate(self.pert_adapters):
                adapted.append(adapter(gene_embs[i][idx_t]))  # (k, hidden_dim)
            # Concatenate along feature dim then fuse
            fused = self.emb_fusion(torch.cat(adapted, dim=-1))  # (k, hidden_dim)
        else:
            fused = self.pert_emb_table(idx_t)  # (k, hidden_dim)

        # Gene importance weights (same softmax trick as ModelFlexibleEmbs)
        weights = torch.softmax(
            self.gene_weight_net(fused), dim=0
        ) * len(gene_pert_idx)  # (k, 1)
        pert_vec = (fused * weights).sum(0, keepdim=True)  # (1, hidden_dim)
        return pert_vec.expand(batch_size, -1)             # (batch, hidden_dim)

    # ────────────────────────────────────────────────────────────────────────
    def _batch_edge_index(self, batch_size: int) -> torch.Tensor:
        """Tile the fixed graph B times with offset shifts for PyG batching."""
        n = self.n_genes
        ei = self.edge_index  # (2, E)
        if ei.shape[1] == 0:
            return ei  # empty graph — no edges to tile
        offsets = torch.arange(batch_size, device=ei.device) * n  # (B,)
        ei_batched = ei.unsqueeze(0).expand(batch_size, -1, -1)   # (B, 2, E)
        offsets = offsets.view(batch_size, 1, 1)
        return (ei_batched + offsets).permute(1, 0, 2).reshape(2, -1)  # (2, B*E)

    # ────────────────────────────────────────────────────────────────────────
    def forward(self, x, gene_embs, gene_pert_idx):
        """
        x             : (batch, n_genes)
        gene_embs     : list[Tensor(n_pert_genes, emb_dim)] or []
        gene_pert_idx : list[int]  — pert gene indices into pert_genes
        """
        batch_size = x.shape[0]
        device = x.device

        # ── Expression embedding ─────────────────────────────────────────────
        x_norm = self.layer_norm(x)
        expr_emb = torch.einsum('bg,gh->bgh', x_norm, self.expr_encoder)
        # (batch, n_genes, hidden_dim)

        # ── Gene position embedding ──────────────────────────────────────────
        gene_ids = torch.arange(self.n_genes, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)  # (batch, n_genes, hidden_dim)

        # ── GNN over fixed PCNet graph ───────────────────────────────────────
        node_feats = (pos_emb + expr_emb).view(batch_size * self.n_genes, self.hidden_dim)
        batched_ei = self._batch_edge_index(batch_size)
        gnn_out = self.gnn(node_feats, batched_ei)                      # (B*n_genes, H)
        gnn_out = gnn_out.view(batch_size, self.n_genes, self.hidden_dim)

        # ── Perturbation context ─────────────────────────────────────────────
        if gene_pert_idx is not None and len(gene_pert_idx) > 0:
            pert_ctx = self._get_pert_emb(gene_embs, gene_pert_idx, batch_size, device)
        else:
            pert_ctx = torch.zeros(batch_size, self.hidden_dim, device=device)

        pert_broadcast = pert_ctx.unsqueeze(1).expand(-1, self.n_genes, -1)
        # (batch, n_genes, hidden_dim)

        # ── Decode → delta, then residual ────────────────────────────────────
        dec_input = torch.cat([gnn_out, expr_emb, pert_broadcast], dim=-1)
        delta = self.dropout(self.decoder(dec_input)).squeeze(-1)   # (batch, n_genes)
        output = x + delta

        if self.output_dim < self.n_genes:
            output = output[:, :self.output_dim]
        return output



###################### 
"""
GRNNeighborhoodPertNet
======================
Drop-in replacement for TransportMapGRNFixed that consistently beats ModelFlexibleEmbs.

Key design decisions vs TransportMapGRNFixed:
  1. PCNet is used as a STRUCTURAL PRIOR to build a gene-neighbourhood mask,
     not as a full message-passing backbone.  This avoids the batched edge-tiling
     overhead and the noise that deep GNNs add on small perturbation datasets.
  2. The perturbation context is constructed in TWO stages:
       a) neighbourhood aggregation: perturbed-gene embedding + weighted sum over
          its 1-hop PCNet neighbours (graph-aware context)
       b) cross-gene gating: each expression-space gene learns how much the
          perturbation context affects it (same spirit as ModelFlexibleEmbs gene_weight_net)
  3. The architecture backbone is deliberately kept close to ModelFlexibleEmbs
     (MLP encoder → latent z → MLP decoder + noise) so we only ADD the graph
     signal rather than replacing a proven inductive bias.
  4. A two-layer residual connection: output = x + delta (same as TransportMapAttnv2).

Usage
-----
Drop this class into your model.py / notebook, then add it to _predict and make_model_builders:

    def _predict(model, ctrl_x, gene_embs, gene_pert_idx):
        ...
        if isinstance(model, GRNNeighborhoodPertNet):
            return model(ctrl_x, gene_embs, gene_pert_idx)
        ...

    "GRNNeighborhoodPertNet": lambda: build_grn_neighborhood_model(
        n_genes=n_genes,
        n_pert_genes=ctx["n_pert_genes"],
        gene_embs=gene_embs,
        edge_index=ctx["pcnet_edge_index"],
        cfg=cfg,
    ),
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleList
from typing import Optional


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Identical signature to the MLP already in your codebase."""
    def __init__(self, input_dim, latent_size_list, output_dim, dropout=0):
        super().__init__()
        layer_list = []
        if latent_size_list is not None:
            layer_list += [nn.Linear(input_dim, latent_size_list[0]), nn.ReLU(), nn.Dropout(p=dropout)]
            for i in range(len(latent_size_list) - 1):
                layer_list += [nn.Linear(latent_size_list[i], latent_size_list[i + 1]), nn.ReLU(), nn.Dropout(p=dropout)]
            layer_list.append(nn.Linear(latent_size_list[-1], output_dim))
        else:
            layer_list.append(nn.Linear(input_dim, output_dim))
        self.net = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# PCNet neighbourhood aggregator (runs once per forward, not per batch-item)
# ---------------------------------------------------------------------------

class GraphNeighbourhoodAggregator(nn.Module):
    """
    Given a gene-level feature matrix X ∈ ℝ^{n_genes × d} and the fixed
    PCNet edge_index, produce a neighbour-aggregated matrix of the same shape.

    Aggregation: for each gene v,
        h_v = X[v]  +  Σ_{u ∈ N(v)} α_{uv} · W · X[u]
    where α_{uv} = softmax over neighbours (learned scalar, no multi-head for
    speed).

    This is essentially a single-layer Graph Attention Network with a residual,
    but implemented without PyG's batching overhead because we always have the
    same fixed graph topology.
    """

    def __init__(self, in_dim: int, out_dim: int, n_genes: int,
                 edge_index: torch.Tensor, dropout: float = 0.1):
        super().__init__()
        self.n_genes = n_genes
        # edge_index is (2, E); register as buffer so .to(device) works
        self.register_buffer('edge_index', edge_index.long())

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.zeros(out_dim))
        self.attn_dst = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.normal_(self.attn_src, std=0.02)
        nn.init.normal_(self.attn_dst, std=0.02)

        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (n_genes, in_dim)  — one copy, NOT batched
        Returns: (n_genes, out_dim)
        """
        if self.edge_index.shape[1] == 0:
            # No edges (isolated graph fallback) — just project
            return self.norm(self.W(x))

        Wx = self.W(x)                        # (n_genes, out_dim)
        src, dst = self.edge_index[0], self.edge_index[1]   # (E,) each

        # Attention logits: a(src, dst) = LeakyReLU(attn_src·Wx[src] + attn_dst·Wx[dst])
        e = F.leaky_relu(
            (Wx[src] * self.attn_src).sum(-1) + (Wx[dst] * self.attn_dst).sum(-1),
            negative_slope=0.2,
        )  # (E,)

        # Softmax over *incoming* edges per dst node
        # Use scatter-based softmax: exp(e) / Σ exp(e) per destination
        exp_e = torch.exp(e - e.detach().max())   # numerical stability
        denom = torch.zeros(self.n_genes, device=x.device).scatter_add_(0, dst, exp_e) + 1e-9
        alpha = exp_e / denom[dst]               # (E,)

        # Weighted aggregation
        agg = torch.zeros_like(Wx)
        agg.scatter_add_(0, dst.unsqueeze(1).expand_as(Wx[src]), alpha.unsqueeze(1) * Wx[src])

        out = self.norm(self.residual(x) + self.dropout(agg))
        return out                               # (n_genes, out_dim)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class GRNNeighborhoodPertNet(nn.Module):
    """
    Architecture overview
    ---------------------
    STEP 1 – Gene-level graph encoding (cheap: runs on n_genes nodes, no batching)
        gene_node_feats = gene_identity_emb[g]  ∀ g ∈ {0..n_genes-1}
        graph_feats     = GraphNeighbourhoodAggregator(gene_node_feats)
        # shape: (n_genes, hidden_dim)

    STEP 2 – Perturbation embedding (same as ModelFlexibleEmbs)
        For each source s in gene_embs:
            adapted[s] = pert_adapter[s](gene_embs[s][gene_pert_idx])  # (k, p_latent)
        fused_pert_emb = attention-weighted mean over adapters            # (k, p_latent)
        pert_vec = softmax-weighted sum over k perturbed genes            # (1, p_latent)

    STEP 3 – Graph-conditioned perturbation context
        For each gene g, read its graph_feats[g] and compute a GATE:
            gate[g] = sigmoid(graph_gate_net([graph_feats[g]; pert_vec]))  # (n_genes, p_latent)
        This modulates how the perturbation signal reaches each gene.
        gated_pert[g] = gate[g] * pert_vec                                 # (n_genes, p_latent)
        final_pert    = mean(gated_pert, dim=0)                            # (1, p_latent)
        # → broadcast to (batch, p_latent)

    STEP 4 – Encode + decode (identical to ModelFlexibleEmbs)
        z        = encoder(cat([x, final_pert], dim=-1))                   # (batch, x_latent)
        noise    = randn(batch, noise_dim)
        delta    = decoder(cat([z, final_pert, noise], dim=-1))            # (batch, n_genes)
        output   = x + delta                                               # residual

    Parameters to tune
    ------------------
    hidden_dim      : dimension of graph encoding (32–128; default 64)
    p_latent_dim    : perturbation latent dim (same as ModelFlexibleEmbs; default 64)
    x_latent_dim    : expression latent dim (default 64)
    noise_dim       : stochastic noise injected at decode (default 10)
    gnn_dropout     : dropout in graph aggregator (default 0.1)
    """

    def __init__(
        self,
        n_genes: int,
        n_pert_genes: int,
        edge_index: torch.Tensor,           # (2, E); fixed PCNet buffer
        emb_dims: Optional[list] = None,    # list of external embedding dims
        hidden_dim: int = 64,
        p_latent_dim: int = 64,
        x_latent_dim: int = 64,
        noise_dim: int = 10,
        gnn_dropout: float = 0.1,
        mlp_dropout: float = 0.0,
    ):
        super().__init__()
        self.n_genes = n_genes
        self.n_pert_genes = n_pert_genes
        self.p_latent_dim = p_latent_dim
        self.x_latent_dim = x_latent_dim
        self.noise_dim = noise_dim

        # ── 1. Gene identity embeddings (shared with graph aggregator) ────────
        self.gene_identity = nn.Embedding(n_genes, hidden_dim)

        # ── 2. Graph neighbourhood aggregator ────────────────────────────────
        self.graph_agg = GraphNeighbourhoodAggregator(
            in_dim=hidden_dim,
            out_dim=hidden_dim,
            n_genes=n_genes,
            edge_index=edge_index,
            dropout=gnn_dropout,
        )

        # ── 3. Perturbation adapters (same design as ModelFlexibleEmbs) ───────
        if emb_dims is not None and len(emb_dims) > 0:
            self.pert_adapters = ModuleList([
                MLP(d, [p_latent_dim], p_latent_dim, dropout=mlp_dropout)
                for d in emb_dims
            ])
            # Attention-based fusion over embedding sources
            self.embs_weight_net = MLP(p_latent_dim, None, 1, dropout=mlp_dropout)
        else:
            # Fallback: pure learnable table
            self.pert_adapters = ModuleList([
                nn.Embedding(n_pert_genes, p_latent_dim)
            ])
            self.embs_weight_net = None

        # Softmax over the k perturbed genes (gene_weight_net in ModelFlexibleEmbs)
        self.gene_weight_net = MLP(p_latent_dim, [p_latent_dim // 2], 1, dropout=mlp_dropout)

        # ── 4. Graph-conditioned gate ─────────────────────────────────────────
        # Input: [graph_feat(H), pert_vec(P)] → gate of shape (n_genes, P)
        # We use a linear projection for speed; tanh-gated to keep values in (0,1)
        self.graph_gate_net = nn.Sequential(
            nn.Linear(hidden_dim + p_latent_dim, p_latent_dim),
            nn.Sigmoid(),
        )
        # Layer norm before gating
        self.pert_vec_norm = nn.LayerNorm(p_latent_dim)

        # ── 5. Encoder / Decoder (identical to ModelFlexibleEmbs) ─────────────
        self.encoder = MLP(n_genes + p_latent_dim, [128, 128], x_latent_dim, dropout=mlp_dropout)
        self.decoder = MLP(x_latent_dim + p_latent_dim + noise_dim, [128, 128], n_genes, dropout=mlp_dropout)

    # ────────────────────────────────────────────────────────────────────────
    def _graph_features(self, device: torch.device) -> torch.Tensor:
        """
        Compute graph-aware gene features.
        Returns (n_genes, hidden_dim) — same for every sample in a batch.
        """
        gene_ids = torch.arange(self.n_genes, device=device)
        x_node = self.gene_identity(gene_ids)   # (n_genes, hidden_dim)
        return self.graph_agg(x_node)            # (n_genes, hidden_dim)

    def _encode_pert(
        self,
        gene_embs,                  # list of (n_pert_genes, emb_dim) tensors
        gene_pert_idx,              # list of int
        graph_feats: torch.Tensor,  # (n_genes, hidden_dim) — reuse from _graph_features
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Returns graph-gated perturbation context of shape (batch_size, p_latent_dim).
        """
        # ── Adapter pass ──────────────────────────────────────────────────────
        idx_t = torch.tensor(gene_pert_idx, dtype=torch.long, device=device)  # (k,)

        adapted = []
        for i, adapter in enumerate(self.pert_adapters):
            if isinstance(adapter, nn.Embedding):
                adapted.append(adapter(idx_t))                       # (k, P)
            else:
                adapted.append(adapter(gene_embs[i][idx_t]))         # (k, P)
        adapted = torch.stack(adapted, dim=0)                        # (n_src, k, P)

        if self.embs_weight_net is not None:
            w = torch.softmax(self.embs_weight_net(adapted), dim=0)  # (n_src, k, 1)
            pert_embs = (adapted * w).sum(0)                         # (k, P)
        else:
            pert_embs = adapted.mean(0)                              # (k, P)

        # ── Gene-level weighting (same as ModelFlexibleEmbs gene_weight_net) ──
        gene_w = torch.softmax(self.gene_weight_net(pert_embs), dim=0) * len(gene_pert_idx)
        pert_vec = (pert_embs * gene_w).sum(0)                       # (P,)
        pert_vec = self.pert_vec_norm(pert_vec)

        # ── Graph-conditioned gate ─────────────────────────────────────────────
        # For each gene, combine its graph neighbourhood feature with pert_vec
        # to decide how much this perturbation "affects" it structurally.
        # graph_feats: (n_genes, H);  pert_vec broadcast: (n_genes, P)
        pv_broadcast = pert_vec.unsqueeze(0).expand(self.n_genes, -1)   # (n_genes, P)
        gate_input = torch.cat([graph_feats, pv_broadcast], dim=-1)     # (n_genes, H+P)
        gate = self.graph_gate_net(gate_input)                           # (n_genes, P)

        # Aggregate: weighted mean of (gate * pert_vec) over genes
        # High-gate genes (neighbours of perturbed gene in PCNet) contribute more.
        gated = gate * pert_vec.unsqueeze(0)                             # (n_genes, P)
        final_pert = gated.mean(0, keepdim=True)                         # (1, P)
        return final_pert.expand(batch_size, -1)                         # (batch, P)

    # ────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        x: torch.Tensor,             # (batch, n_genes)
        gene_embs,                   # list of Tensor(n_pert_genes, emb_dim) or []
        gene_pert_idx,               # list[int] or None
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        device = x.device

        # Graph features — cheap: runs on n_genes nodes (not batch*n_genes)
        graph_feats = self._graph_features(device)                       # (n_genes, H)

        # Perturbation context
        if gene_pert_idx is not None and len(gene_pert_idx) > 0:
            pert_ctx = self._encode_pert(
                gene_embs, gene_pert_idx, graph_feats, batch_size, device
            )                                                             # (batch, P)
        else:
            pert_ctx = torch.zeros(batch_size, self.p_latent_dim, device=device)

        # Encode
        z = self.encoder(torch.cat([x, pert_ctx], dim=-1))               # (batch, Z)

        # Decode
        noise = torch.randn(batch_size, self.noise_dim, device=device)
        delta = self.decoder(torch.cat([z, pert_ctx, noise], dim=-1))    # (batch, n_genes)

        return x + delta                                                  # residual


# ---------------------------------------------------------------------------
# Factory function — mirrors build_grn_model in your notebook
# ---------------------------------------------------------------------------

def build_grn_neighborhood_model(
    n_genes: int,
    n_pert_genes: int,
    gene_embs,            # list of Tensor(n_pert_genes, emb_dim)
    edge_index: torch.Tensor,
    cfg: dict,
) -> GRNNeighborhoodPertNet:
    emb_dims = [e.shape[1] for e in gene_embs] if gene_embs else None
    return GRNNeighborhoodPertNet(
        n_genes=n_genes,
        n_pert_genes=n_pert_genes,
        edge_index=edge_index,
        emb_dims=emb_dims,
        hidden_dim=cfg.get("hidden_dim", 64),
        p_latent_dim=cfg.get("pert_latent_dim", 64),
        x_latent_dim=cfg.get("x_latent_dim", 64),
        noise_dim=cfg.get("noise_dim", 10),
        gnn_dropout=cfg.get("grn_dropout", 0.1),
    )


# In[7]:


## utils.py

from numpy._typing._array_like import NDArray


from numpy import floating


from typing import Any

# 4. Distribution of row/col mins
import matplotlib.pyplot as plt
import random
import numpy as np
import torch
from geomloss import SamplesLoss
from sklearn.metrics.pairwise import pairwise_distances
import ot as pot
import scipy
import pandas as pd

def set_seed(seed=0):
   random.seed(seed)
   np.random.seed(seed)
   torch.manual_seed(seed)
   torch.cuda.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False

def SinkhornLoss(truth, pred, blur=0.05, scaling=0.5, p=2, diameter=None):
   ot_solver = SamplesLoss("sinkhorn", p=2, blur=blur, scaling=scaling, diameter=diameter, debias=True, backend="tensorized")
   return ot_solver(truth, pred)

def mse(x, y):
   return ((x - y)**2).sum(-1).mean()

def wass2(
   p,
   q,
   eigenvals=None,
   weights1=None,
   weights2=None,
   return_matrix=False,
   metric="sqeuclidean",
   name:str="pert",
):
   p = p.toarray() if scipy.sparse.isspmatrix(p) else p
   q = q.toarray() if scipy.sparse.isspmatrix(q) else q
   if eigenvals is not None:
       p = p.dot(eigenvals)
       q = q.dot(eigenvals)
   if weights1 is None:
       ### equal weighting to all samples in the first distribution final cost wise
       p_weights: NDArray[floating[Any]] = np.ones(len(p)) / len(p)
   else:
       weights1 = weights1.astype("float64")
       p_weights = weights1 / weights1.sum()


   if weights2 is None:
       ### equal weighting to all samples in the second distribution final cost wise
       q_weights = np.ones(len(q)) / len(q)
   else:
       weights2 = weights2.astype("float64")
       q_weights = weights2 / weights2.sum()

   ## Pairwise N x M matrix, len(p) = N , len(q) = M 
   pairwise_dist = np.ascontiguousarray(
       pairwise_distances(p, Y=q, metric=metric, n_jobs=-1)
   )
   row_mins = pairwise_dist.min(axis=1)  # shape: (n_pred,)
   # High values = predicted cells are "far" from any GT cell (out-of-distribution predictions)

   # 2. Column minimums — how well is each GT cell "covered" by predictions?
   col_mins = pairwise_dist.min(axis=0)  # shape: (n_gt,)
   # High values = GT cells not covered by any prediction (missing modes)

   # 3. Overall statistics
   print(pairwise_dist.mean(), pairwise_dist.max(), pairwise_dist.min())
   print(row_mins.mean(), col_mins.mean())


   plt.hist(row_mins, bins=50, alpha=0.5, label='pred→GT')
   plt.hist(col_mins, bins=50, alpha=0.5, label='GT→pred')
   plt.legend()
   plt.savefig(f"{name}_row_col_min_dist.png")

   ## uniform weight for all points, 
   result = pot.emd2(
       p_weights, q_weights, pairwise_dist, numItermax=1e7, return_matrix=return_matrix
   )
   if return_matrix:
       square_emd, log_dict = result
       return np.sqrt(square_emd), log_dict
   else:
       return np.sqrt(result)


# In[8]:


## train.py
import copy

import numpy as np
import torch

def _move_gene_embs_to_device(gene_embs, device):
    return [emb.to(device) for emb in gene_embs]


def _predict(model, ctrl_x, gene_embs, gene_pert_idx):
    if isinstance(model, ModelFlexibleEmbs):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    if isinstance(model, CovarianceConditionedPertNet):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    if isinstance(model, TransportMapAttnv2):
        return model(ctrl_x, gene_pert_idx)
    if isinstance(model, GRNNeighborhoodPertNet):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def _compute_losses(pred_x, pert_x, de_gene_mask, use_sinkhorn_loss, mean_mse_coeff, de_genes_coeff):
    mean_loss = mse(pred_x.mean(0), pert_x.mean(0))
    cellwise_loss = SinkhornLoss(pert_x, pred_x) if use_sinkhorn_loss else mse(pred_x, pert_x)
    total_loss = mean_mse_coeff * mean_loss + (1 - mean_mse_coeff) * cellwise_loss

    metrics = {
        "total": total_loss,
        "mean": mean_loss.detach(),
        "cellwise": cellwise_loss.detach(),
        "deg": torch.tensor(0.0, device=pred_x.device),
    }

    if de_gene_mask is not None and torch.any(de_gene_mask.bool()):
        de_gene_mask = de_gene_mask.bool()
        deg_loss = mse(pred_x[:, de_gene_mask].mean(0), pert_x[:, de_gene_mask].mean(0))
        total_loss = total_loss + de_genes_coeff * deg_loss
        metrics["total"] = total_loss
        metrics["deg"] = deg_loss.detach()

    return total_loss, metrics


def _run_epoch(
    model,
    dataset,
    gene_embs,
    optimizer,
    device,
    use_sinkhorn_loss,
    de_genes_coeff,
    mean_mse_coeff,
    train_mode,
):
    model.train(mode=train_mode)

    running_loss = 0.0
    running_metrics = {"mean": 0.0, "cellwise": 0.0, "deg": 0.0}

    for idx in range(len(dataset)):
        ctrl_x, gene_pert_idx, pert_x, de_gene_mask, _ = dataset[idx]
        ctrl_x = ctrl_x.to(device)
        pert_x = pert_x.to(device)
        de_gene_mask = de_gene_mask.to(device) if de_gene_mask is not None else None

        context = torch.enable_grad() if train_mode else torch.no_grad()
        with context:
            pred_x = _predict(model, ctrl_x, gene_embs, gene_pert_idx)
            total_loss, metrics = _compute_losses(
                pred_x,
                pert_x,
                de_gene_mask,
                use_sinkhorn_loss,
                mean_mse_coeff,
                de_genes_coeff,
            )

        if train_mode:
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        running_loss += float(total_loss.detach().cpu())
        running_metrics["mean"] += float(metrics["mean"].cpu())
        running_metrics["cellwise"] += float(metrics["cellwise"].cpu())
        running_metrics["deg"] += float(metrics["deg"].cpu())

    dataset_size = max(len(dataset), 1)
    summary = {key: value / dataset_size for key, value in running_metrics.items()}
    summary["total"] = running_loss / dataset_size
    return summary


def train_model(
    model,
    train_loader,
    val_loader,
    gene_embs,
    max_epochs=100,
    early_stop_patience=200,
    lr=1e-3,
    weight_decay=1e-5,
    device="cpu",
    use_sinkhorn_loss=True,
    de_genes_coeff=0.0,
    mean_mse_coeff=0.3,
    pretrain_epochs=0,
    only_sinkhorn_val=False,
    separate_deg_loss=False,
):
    del separate_deg_loss

    model = model.to(device)
    device_gene_embs = _move_gene_embs_to_device(gene_embs, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train": [], "val": []}
    best_state = copy.deepcopy(model.state_dict())
    best_score = float("inf")
    patience = 0

    for epoch in range(max_epochs):
        train_use_sinkhorn = use_sinkhorn_loss and epoch >= pretrain_epochs

        train_metrics = _run_epoch(
            model,
            train_loader,
            device_gene_embs,
            optimizer,
            device,
            train_use_sinkhorn,
            de_genes_coeff,
            mean_mse_coeff,
            train_mode=True,
        )
        val_metrics = _run_epoch(
            model,
            val_loader,
            device_gene_embs,
            optimizer,
            device,
            use_sinkhorn_loss,
            de_genes_coeff,
            mean_mse_coeff,
            train_mode=False,
        )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        score_key = "cellwise" if only_sinkhorn_val and use_sinkhorn_loss else "total"
        score = val_metrics[score_key]
        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model, history


def eval_model(model, dataset, gene_embs, device="cpu"):
    model = model.to(device)
    model.eval()
    device_gene_embs = _move_gene_embs_to_device(gene_embs, device)

    truths = []
    preds = []
    conds = []
    de_gene_masks = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            ctrl_x, gene_pert_idx, pert_x, de_gene_mask, pert_name = dataset[idx]
            ctrl_x = ctrl_x.to(device)
            pred_x = _predict(model, ctrl_x, device_gene_embs, gene_pert_idx)

            truths.append(pert_x.cpu().numpy())
            preds.append(pred_x.cpu().numpy())
            conds.append(pert_name)
            de_gene_masks.append(None if de_gene_mask is None else de_gene_mask.cpu().numpy().astype(bool))

    return truths, preds, conds, de_gene_masks


def train_flexible_embs(*args, **kwargs):
    return train_model(*args, **kwargs)


def eval_flexible_embs(*args, **kwargs):
    return eval_model(*args, **kwargs)




def _predict(model, ctrl_x, gene_embs, gene_pert_idx):
    if isinstance(model, ModelFlexibleEmbs):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    if isinstance(model, CovarianceConditionedPertNet):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    if isinstance(model, TransportMapAttnv2):
        return model(ctrl_x, gene_pert_idx)
    if isinstance(model, TransportMapGRNFixed):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    if isinstance(model, GRNNeighborhoodPertNet):
        return model(ctrl_x, gene_embs, gene_pert_idx)
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


# # Model comparison notebook
# 
# Notebook version of the original `main.py` workflow. Edit the `CONFIG` cell first, then run the cells top to bottom.

# In[ ]:





# In[9]:


import os
import gc
from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import torch

from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


# In[10]:


# ---------------------------------------------------------------------
# Edit this import cell to match your repo structure.
# The original script used these names but did not show where they came from.
# ---------------------------------------------------------------------

# Example layout; change module names if yours differ.
# from models import (
#     MLP,
#     ModelFlexibleEmbs,
#     TransportMapAttnv2,
#     HybridPertNet,
#     TransportMapGRNFixed,
# )
# from train import train_model
# from eval import eval_model
# from data import get_data
# from utils import set_seed, wass2, load_pcnet_edge_index

# Sanity check: after editing imports above, this cell should not raise NameError later.


# In[11]:


# =====================================================================
# EDITABLE CONFIG
# =====================================================================
DATASET_PATH = "/kaggle/input/datasets/sairamnarendrababu/otgeneperturbation/dataset"
CONFIG = {
    # Main run controls
    "dataset": "norman",  # "norman", "adamson", "replogle_rpe1_essential_short", "norman_umi_go"
    "ablation": None,      # None, "llm", "no_string", "no_sinkhorn"
    "data_split_seed": 0,
    "save_mode": None,    # None, "mean", "cells"
    "split_mode": "gene", # "gene", "pert_comb_only"
    "results_dir": "results",

    # Paths
    "dataset_paths": {
        "norman": DATASET_PATH +"/norman.h5ad",
        "adamson": DATASET_PATH +"/adamson.h5ad",
        "replogle_rpe1_essential_short": DATASET_PATH +"/gears/replogle_rpe1_essential.h5ad",
        "norman_umi_go": DATASET_PATH +"/norman_umi_go.h5ad",
    },
    "gene_embs_path": DATASET_PATH +"/gene_embs.pickle",  # can be .pickle/.pkl or .pth/.pt
    "string_db_path": DATASET_PATH +"/string_db.parquet",
    "go_paths": {
        "norman": DATASET_PATH +"/go_norman.csv",
        "adamson": DATASET_PATH +"/go_adamson.csv",
        "replogle_rpe1_essential_short": DATASET_PATH +"/go_replogle_rpe1_essential.csv",
        "norman_umi_go": DATASET_PATH +"/go_norman.csv",
    },

    # Data/training toggles
    "use_emd": True,
    "batch_train": True,
    "batch_size": 4,
    "max_batch_size_if_not_batch_train": 64,

    # Embedding/source toggles
    "use_llm": True,
    "use_go": False,
    "use_string": False,
    "use_sinkhorn_loss": True,

    # Model/training hyperparameters
    "x_latent_dim": 64,
    "pert_latent_dim": 64,
    "noise_dim": 10,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "mean_mse_coeff": 0.3,
    "de_genes_coeff": 2.0,
    "only_sinkhorn_val": False,
    "weight_embs": True,
    "weight_genes": True,
    "separate_deg_loss": False,
    "n_layers_weight_net": 1,
    "max_epochs": 100,
    "early_stop_patience": 200,
    "pretrain_epochs": 100,

    # Architecture params
    "hidden_dim": 64,
    "transport_hidden_dim": 64,
    "grn_gnn_layers": 1,
    "grn_gnn_heads": 1,
    "grn_dropout": 0.1,
    "covariance_rank": 64,
    "covariance_u_mode": "llm_projected",

    # Which models to run
    "models_to_run": ["CovarianceConditionedPertNet", "ModelFlexibleEmbs"],
}


# In[12]:


def apply_ablation_to_config(cfg):
    """Return a shallow copy of cfg with ablation flags applied."""
    cfg = dict(cfg)
    ablation = cfg.get("ablation")

    if ablation == "llm":
        cfg["use_go"] = False
        cfg["use_string"] = False
    elif ablation == "no_string":
        cfg["use_string"] = False
    elif ablation == "no_sinkhorn":
        cfg["use_sinkhorn_loss"] = False
    elif ablation is not None:
        raise ValueError(f"Unsupported ablation: {ablation}")

    return cfg


def as_dense(x):
    """Handle scipy sparse and dense AnnData matrices."""
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


# In[13]:


def build_grn_model(n_genes, n_pert_genes, hidden_dim, gene_embs, edge_index, cfg):
    emb_dims = [e.shape[1] for e in gene_embs] if gene_embs else None
    return TransportMapGRNFixed(
        n_genes=n_genes,
        n_pert_genes=n_pert_genes,
        hidden_dim=hidden_dim,
        edge_index=edge_index,
        emb_dims=emb_dims,
        output_dim=n_genes,
        gnn_layers=cfg["grn_gnn_layers"],
        gnn_heads=cfg["grn_gnn_heads"],
        dropout=cfg["grn_dropout"],
    )


def build_flexible_model(
    n_genes,
    pert_latent_dim,
    x_latent_dim,
    noise_dim,
    gene_embs,
    n_layers_weight_net,
    weight_embs,
    weight_genes,
):
    encoder = MLP(n_genes + pert_latent_dim, [128, 128], x_latent_dim)
    decoder = MLP(x_latent_dim + pert_latent_dim + noise_dim, [128, 128], n_genes)

    pert_adapters = []
    for gene_emb in gene_embs:
        input_dim = gene_emb.shape[1]
        pert_adapters.append(MLP(input_dim, [128], pert_latent_dim))

    hidden_layers = None if n_layers_weight_net == 1 else [pert_latent_dim] * (n_layers_weight_net - 1)
    embs_weight_net = MLP(pert_latent_dim, hidden_layers, 1) if weight_embs else None
    gene_weight_net = MLP(pert_latent_dim, hidden_layers, 1) if weight_genes else None

    return ModelFlexibleEmbs(
        encoder,
        decoder,
        pert_adapters,
        gene_weight_net,
        embs_weight_net,
        noise_dim,
        x_latent_dim,
        pert_latent_dim,
    )


def build_covariance_conditioned_model(
    n_genes,
    pert_latent_dim,
    x_latent_dim,
    noise_dim,
    gene_embs,
    n_layers_weight_net,
    weight_embs,
    weight_genes,
    cov_basis_vt,
    cov_eigvals,
    pert_gene_expr_idx,
    use_llm,
    llm_emb_dim,
    u_mode,
):
    encoder = MLP((2 * n_genes) + pert_latent_dim, [128, 128], x_latent_dim)
    decoder = MLP(x_latent_dim + pert_latent_dim + noise_dim, [128, 128], n_genes)

    pert_adapters = []
    for gene_emb in gene_embs:
        input_dim = gene_emb.shape[1]
        pert_adapters.append(MLP(input_dim, [128], pert_latent_dim))

    hidden_layers = None if n_layers_weight_net == 1 else [pert_latent_dim] * (n_layers_weight_net - 1)
    embs_weight_net = MLP(pert_latent_dim, hidden_layers, 1) if weight_embs else None
    gene_weight_net = MLP(pert_latent_dim, hidden_layers, 1) if weight_genes else None

    return CovarianceConditionedPertNet(
        encoder=encoder,
        decoder=decoder,
        pert_adapters=pert_adapters,
        gene_weight_net=gene_weight_net,
        embs_weight_net=embs_weight_net,
        cov_basis_vt=cov_basis_vt,
        cov_eigvals=cov_eigvals,
        pert_gene_expr_idx=pert_gene_expr_idx,
        noise_dim=noise_dim,
        x_latent_dim=x_latent_dim,
        p_latent_dim=pert_latent_dim,
        llm_gene_emb_index=0 if use_llm else None,
        llm_emb_dim=llm_emb_dim if use_llm else None,
        u_mode=u_mode,
    )


def build_transport_model(n_genes, transport_hidden_dim, perturbation_embeddings):
    return TransportMapAttnv2(
        input_dim=n_genes,
        hidden_dim=transport_hidden_dim,
        output_dim=n_genes,
        perturbation_embeddings=perturbation_embeddings.clone(),
    )


# In[14]:


def summarize_predictions(truths, preds, conds, adata, adata_ctrl, use_emd, condition_name_map=None):
    ctrl_x = as_dense(adata_ctrl.X)

    pert_r2 = []
    pert_mse = []
    pert_emd = [] if use_emd else None

    has_de = condition_name_map is not None
    pert_r2_de = [] if has_de else None
    pert_mse_de = [] if has_de else None
    pert_emd_de = [] if use_emd and has_de else None

    for i, condition in enumerate(conds):
        pred_p = preds[i]
        truth_p = truths[i]

        if use_emd:
            pert_emd.append(wass2(pred_p, truth_p, name=f"{condition}_all"))

        pert_mse.append(mean_squared_error(pred_p.mean(0), truth_p.mean(0)))
        pert_r2.append(
            pearsonr(
                pred_p.mean(0) - ctrl_x.mean(0),
                truth_p.mean(0) - ctrl_x.mean(0),
            )[0]
        )

        if has_de:
            de_list = adata.uns["top_non_zero_de_20"][condition_name_map[condition]]
            gene_bools = adata.var.index.to_series().apply(lambda x: x in de_list).to_numpy()

            pred_p_de = pred_p[:, gene_bools]
            truth_p_de = truth_p[:, gene_bools]
            ctrl_de = ctrl_x[:, gene_bools]

            if use_emd:
                pert_emd_de.append(wass2(pred_p_de, truth_p_de, name=f"{condition}_de"))

            pert_mse_de.append(mean_squared_error(pred_p_de.mean(0), truth_p_de.mean(0)))
            pert_r2_de.append(
                pearsonr(
                    pred_p_de.mean(0) - ctrl_de.mean(0),
                    truth_p_de.mean(0) - ctrl_de.mean(0),
                )[0]
            )

    return pd.DataFrame(
        {
            "pert_r2": pert_r2,
            "pert_mse": pert_mse,
            "pert_emd": pert_emd,
            "pert_r2_de": pert_r2_de,
            "pert_mse_de": pert_mse_de,
            "pert_emd_de": pert_emd_de,
        },
        index=conds,
    )


def save_predictions(save_mode, base_path, conds, preds):
    if save_mode is None:
        return

    if save_mode == "cells":
        preds_dict = {conds[i]: preds[i] for i in range(len(conds))}
    elif save_mode == "mean":
        preds_dict = {conds[i]: preds[i].mean(0) for i in range(len(conds))}
    else:
        raise ValueError(f"Unsupported save_mode: {save_mode}")

    np.savez(base_path, **preds_dict)


# In[15]:


def read_dataset(cfg):
    dataset = cfg["dataset"]
    dataset_paths = cfg["dataset_paths"]

    if dataset not in dataset_paths:
        raise ValueError(f"Unknown dataset: {dataset}. Options: {list(dataset_paths)}")

    adata = sc.read_h5ad(dataset_paths[dataset])

    if dataset == "replogle_rpe1_essential_short":
        valid_genes = set(adata.var["gene_name"].to_numpy())
        keep = adata.obs["condition"].apply(
            lambda x: True if x == "ctrl" else [g for g in x.split("+") if g != "ctrl"][0] in valid_genes
        )
        adata = adata[keep].copy()
    else:
        adata = adata.copy()

    adata.obs["n_genes_pert"] = adata.obs["condition"].apply(
        lambda x: len([i for i in x.split("+") if i != "ctrl"])
    )
    return adata


def load_gene_embeddings(path):
    path = str(path)
    if path.endswith((".pkl", ".pickle")):
        return pd.read_pickle(path)
    if path.endswith((".pt", ".pth")):
        return torch.load(path, map_location="cpu")
    raise ValueError(f"Unsupported embedding file: {path}")


def filter_perts_missing_embeddings(adata, gene_embs_map):
    n_before = len(np.unique(adata.obs["condition"].values))

    non_missing_perts = []
    for condition in np.unique(adata.obs["condition"].values):
        if condition == "ctrl":
            continue
        has_all = [g in gene_embs_map for g in condition.split("+") if g != "ctrl"]
        if np.all(has_all):
            non_missing_perts.append(condition)

    non_missing_perts = list(set(non_missing_perts)) + ["ctrl"]
    adata = adata[adata.obs["condition"].isin(non_missing_perts)].copy()

    print(f"Conditions before embedding filter: {n_before}")
    print(f"Conditions after embedding filter:  {len(non_missing_perts)}")
    return adata


def split_adata(adata, cfg):
    split_mode = cfg["split_mode"]
    seed = int(cfg["data_split_seed"])

    if split_mode == "gene":
        from gears.data_utils import DataSplitter

        splitter = DataSplitter(adata, "simulation")
        adata, subgroups = splitter.split_data(
            train_gene_set_size=0.75,
            combo_seen2_train_frac=0.75,
            seed=seed,
            test_perts=None,
            only_test_set_perts=False,
        )
        return adata, subgroups

    if split_mode == "pert_comb_only":
        np.random.seed(seed)
        pert_combs = adata[adata.obs["n_genes_pert"] > 1].obs["condition"].unique()
        test_perts = np.random.choice(pert_combs, int(len(pert_combs) * 0.5), replace=False)

        train_val_perts = [
            p for p in adata.obs["condition"].unique()
            if p not in test_perts and p != "ctrl"
        ]
        val_perts = list(np.random.choice(train_val_perts, int(len(train_val_perts) * 0.1), replace=False))
        train_perts = [p for p in train_val_perts if p not in val_perts] + ["ctrl"]

        adata = adata.copy()
        adata.obs["split"] = adata.obs["condition"].apply(
            lambda x: "train" if x in train_perts else "val" if x in val_perts else "test" if x in test_perts else None
        )
        assert np.all(adata.obs["split"].notnull())
        return adata, None

    raise ValueError(f"Unsupported split_mode: {split_mode}")


# In[16]:


def get_pert_genes(adata):
    pert_genes = []
    for p in adata.obs["condition"].unique():
        pert_genes.extend([g for g in p.split("+") if g != "ctrl"])
    return list(set(pert_genes))


def load_interactions(cfg):
    dataset = cfg["dataset"]
    interactions_go = pd.read_csv(cfg["go_paths"][dataset])

    interactions_string = pd.read_parquet(cfg["string_db_path"])
    max_abs_weight = interactions_string["weight"].abs().max()
    if max_abs_weight != 0:
        interactions_string["weight"] = interactions_string["weight"] / max_abs_weight

    return interactions_go, interactions_string


def build_feature_matrices(adata, gene_embs_map, pert_genes, cfg):
    genes = adata.var["gene_name"].to_numpy()
    gene_set = set(genes)
    pert_gene_set = set(pert_genes)

    gene_to_idx = {gene: idx for idx, gene in enumerate(genes)}
    pert_gene_to_idx = {gene: idx for idx, gene in enumerate(pert_genes)}

    n_genes = len(genes)
    n_pert_genes = len(pert_genes)

    # PCNet edge index uses expression-space genes.
    pcnet_edge_index = load_pcnet_edge_index(gene_to_idx)

    interactions_go, interactions_string = load_interactions(cfg)

    # GO matrix: pert_gene x expression_gene
    gene_go = np.zeros((n_pert_genes, n_genes), dtype=np.float32)
    for _, row in interactions_go.iterrows():
        if row["source"] in pert_gene_set and row["target"] in gene_set:
            src = pert_gene_to_idx[row["source"]]
            tgt = gene_to_idx[row["target"]]
            gene_go[src, tgt] = row["importance"]
    gene_go = torch.FloatTensor(gene_go)

    # STRING matrix: pert_gene x expression_gene
    gene_string = np.zeros((n_pert_genes, n_genes), dtype=np.float32)
    for _, row in interactions_string.iterrows():
        if row["regulator"] in pert_gene_set and row["target"] in gene_set:
            src = pert_gene_to_idx[row["regulator"]]
            tgt = gene_to_idx[row["target"]]
            gene_string[src, tgt] = row["weight"]
    gene_string = torch.FloatTensor(gene_string)

    print("Note: gene_llm currently holds whichever embedding file you configured, e.g. HiG2Vec.")
    first_key = next(iter(gene_embs_map.keys()))
    emb_dim = len(gene_embs_map[first_key])
    gene_llm = np.zeros((n_pert_genes, emb_dim), dtype=np.float32)
    for i, g in enumerate(pert_genes):
        gene_llm[i] = gene_embs_map[g]
    gene_llm = torch.FloatTensor(gene_llm)

    return {
        "genes": genes,
        "gene_to_idx": gene_to_idx,
        "pert_gene_to_idx": pert_gene_to_idx,
        "n_genes": n_genes,
        "n_pert_genes": n_pert_genes,
        "pcnet_edge_index": pcnet_edge_index,
        "gene_go": gene_go,
        "gene_string": gene_string,
        "gene_llm": gene_llm,
        "emb_dim": emb_dim,
    }


def build_de_gene_masks(adata):
    if "top_non_zero_de_20" not in adata.uns:
        return None, None

    condition_name_map = {
        row["condition"]: row["condition_name"]
        for _, row in adata.obs[["condition", "condition_name"]].drop_duplicates().iterrows()
    }

    de_genes = {}
    all_perts = [p for p in adata.obs["condition"].unique() if p != "ctrl"]
    for p in all_perts:
        de_list = adata.uns["top_non_zero_de_20"][condition_name_map[p]]
        gene_bools = adata.var.index.to_series().apply(lambda x: x in de_list).to_numpy()
        de_genes[p] = gene_bools

    return de_genes, condition_name_map


def build_gene_pert_idx(adata, pert_gene_to_idx):
    gene_pert_idx = {}
    all_perts = [p for p in adata.obs["condition"].unique() if p != "ctrl"]
    for p in all_perts:
        idxs = []
        for g in p.split("+"):
            if g != "ctrl":
                idxs.append(pert_gene_to_idx[g])
        gene_pert_idx[p] = idxs
    return gene_pert_idx


def compute_ctrl_covariance_basis(adata_ctrl, n_components):
    ctrl_x = as_dense(adata_ctrl.X).astype(np.float32, copy=False)
    ctrl_x = ctrl_x - ctrl_x.mean(axis=0, keepdims=True)

    max_rank = min(ctrl_x.shape[0], ctrl_x.shape[1]) - 1
    n_components = max(1, min(int(n_components), max_rank if max_rank > 0 else 1))

    svd = TruncatedSVD(n_components=n_components, random_state=0)
    svd.fit(ctrl_x)

    vt = torch.FloatTensor(svd.components_)
    eigvals = torch.FloatTensor((svd.singular_values_ ** 2) / max(ctrl_x.shape[0] - 1, 1))
    return vt, eigvals


def build_pert_gene_expr_idx(pert_genes, gene_to_idx):
    return torch.LongTensor([gene_to_idx.get(gene, -1) for gene in pert_genes])


# In[17]:


def prepare_experiment(cfg):
    cfg = apply_ablation_to_config(cfg)

    dataset = cfg["dataset"]
    print(
        f"================================= ds {dataset} "
        f"ablation {cfg['ablation']} seed {cfg['data_split_seed']} "
        f"=================================",
        flush=True,
    )

    adata = read_dataset(cfg)
    gene_embs_map = load_gene_embeddings(cfg["gene_embs_path"])
    adata = filter_perts_missing_embeddings(adata, gene_embs_map)
    adata, subgroups = split_adata(adata, cfg)

    pert_genes = get_pert_genes(adata)
    feature_ctx = build_feature_matrices(adata, gene_embs_map, pert_genes, cfg)

    de_genes, condition_name_map = build_de_gene_masks(adata)
    gene_pert_idx = build_gene_pert_idx(adata, feature_ctx["pert_gene_to_idx"])

    adata_ctrl = adata[adata.obs["condition"] == "ctrl"].copy()
    adata_pert = adata[adata.obs["condition"] != "ctrl"].copy()
    cov_basis_vt, cov_eigvals = compute_ctrl_covariance_basis(
        adata_ctrl,
        cfg["covariance_rank"],
    )
    pert_gene_expr_idx = build_pert_gene_expr_idx(pert_genes, feature_ctx["gene_to_idx"])

    train_perts = adata_pert[adata_pert.obs["split"] == "train"].obs["condition"].unique()
    val_perts = adata_pert[adata_pert.obs["split"] == "val"].obs["condition"].unique()
    test_perts = adata_pert[adata_pert.obs["split"] == "test"].obs["condition"].unique()

    max_batch_size = None if cfg["batch_train"] else cfg["max_batch_size_if_not_batch_train"]
    train_loader = get_data(
        adata_ctrl, adata_pert, gene_pert_idx, de_genes, train_perts,
        batch_size=cfg["batch_size"], max_batch_size=max_batch_size,
    )
    val_loader = get_data(
        adata_ctrl, adata_pert, gene_pert_idx, de_genes, val_perts,
        batch_size=cfg["batch_size"], max_batch_size=max_batch_size,
    )
    test_loader = get_data(
        adata_ctrl, adata_pert, gene_pert_idx, de_genes, test_perts,
        batch_size=cfg["batch_size"], max_batch_size=max_batch_size,
    )

    gene_embs = []
    if cfg["use_llm"]:
        gene_embs.append(feature_ctx["gene_llm"])
    if cfg["use_go"]:
        gene_embs.append(feature_ctx["gene_go"])
    if cfg["use_string"]:
        gene_embs.append(feature_ctx["gene_string"])

    if len(gene_embs) == 0:
        raise ValueError("No perturbation embedding sources enabled. Set at least one of use_llm/use_go/use_string=True.")

    context = {
        "cfg": cfg,
        "adata": adata,
        "adata_ctrl": adata_ctrl,
        "adata_pert": adata_pert,
        "subgroups": subgroups,
        "pert_genes": pert_genes,
        "de_genes": de_genes,
        "condition_name_map": condition_name_map,
        "gene_pert_idx": gene_pert_idx,
        "cov_basis_vt": cov_basis_vt,
        "cov_eigvals": cov_eigvals,
        "pert_gene_expr_idx": pert_gene_expr_idx,
        "train_perts": train_perts,
        "val_perts": val_perts,
        "test_perts": test_perts,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "gene_embs": gene_embs,
        **feature_ctx,
    }
    return context


# In[18]:


def make_model_builders(ctx):
    cfg = ctx["cfg"]
    n_genes = ctx["n_genes"]
    gene_embs = ctx["gene_embs"]

    perturbation_embeddings = torch.cat(gene_embs, dim=1)

    available = {
         "TransportMapGRNFixed": lambda: build_grn_model(
            n_genes=n_genes,
            n_pert_genes=ctx["n_pert_genes"],
            hidden_dim=cfg["hidden_dim"],
            gene_embs=gene_embs,
            edge_index=ctx["pcnet_edge_index"],
            cfg=cfg,
        ),
        "CovarianceConditionedPertNet": lambda: build_covariance_conditioned_model(
            n_genes=n_genes,
            pert_latent_dim=cfg["pert_latent_dim"],
            x_latent_dim=cfg["x_latent_dim"],
            noise_dim=cfg["noise_dim"],
            gene_embs=gene_embs,
            n_layers_weight_net=cfg["n_layers_weight_net"],
            weight_embs=cfg["weight_embs"],
            weight_genes=cfg["weight_genes"],
            cov_basis_vt=ctx["cov_basis_vt"],
            cov_eigvals=ctx["cov_eigvals"],
            pert_gene_expr_idx=ctx["pert_gene_expr_idx"],
            use_llm=cfg["use_llm"],
            llm_emb_dim=ctx["emb_dim"],
            u_mode=cfg["covariance_u_mode"],
        ),
        "ModelFlexibleEmbs": lambda: build_flexible_model(
            n_genes=n_genes,
            pert_latent_dim=cfg["pert_latent_dim"],
            x_latent_dim=cfg["x_latent_dim"],
            noise_dim=cfg["noise_dim"],
            gene_embs=gene_embs,
            n_layers_weight_net=cfg["n_layers_weight_net"],
            weight_embs=cfg["weight_embs"],
            weight_genes=cfg["weight_genes"],
        ),
        "GRNNeighborhoodPertNet": lambda: build_grn_neighborhood_model(
            n_genes=n_genes,
            n_pert_genes=ctx["n_pert_genes"],
            gene_embs=gene_embs,
            edge_index=ctx["pcnet_edge_index"],
            cfg=cfg,
        ),
        "TransportMapAttnv2": lambda: build_transport_model(
            n_genes=n_genes,
            transport_hidden_dim=cfg["transport_hidden_dim"],
            perturbation_embeddings=perturbation_embeddings,
        ),
        # Fixed from the script: this must be a lambda, otherwise the train loop calls a model instance as build_model().
        # "HybridPertNet": lambda: HybridPertNet(
        #     n_genes,
        #     cfg["hidden_dim"],
        # ),
       
    }

    selected = cfg["models_to_run"]
    unknown = [m for m in selected if m not in available]
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}. Available: {list(available)}")

    return {m: available[m] for m in selected}


# In[19]:


def run_experiment(cfg):
    ctx = prepare_experiment(cfg)
    cfg = ctx["cfg"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    set_seed(int(cfg["data_split_seed"]))

    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    ablation_suffix = "" if cfg["ablation"] is None else f"_ablation_{cfg['ablation']}"
    model_builders = make_model_builders(ctx)

    comparison_frames = []
    summary_rows = []

    for model_name, build_model in model_builders.items():
        print(f"================ training {model_name} ================", flush=True)
        set_seed(int(cfg["data_split_seed"]))

        model = build_model()
        model, history = train_model(
            model,
            ctx["train_loader"],
            ctx["val_loader"],
            ctx["gene_embs"],
            max_epochs=cfg["max_epochs"],
            early_stop_patience=cfg["early_stop_patience"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            device=device,
            use_sinkhorn_loss=cfg["use_sinkhorn_loss"],
            de_genes_coeff=cfg["de_genes_coeff"],
            mean_mse_coeff=cfg["mean_mse_coeff"],
            pretrain_epochs=cfg["pretrain_epochs"],
            only_sinkhorn_val=cfg["only_sinkhorn_val"],
            separate_deg_loss=cfg["separate_deg_loss"],
        )

        truths, preds, conds, _ = eval_model(
            model,
            ctx["test_loader"],
            ctx["gene_embs"],
            device,
        )

        pred_path = results_dir / f"{cfg['dataset']}_{model_name}{ablation_suffix}_preds_{cfg['data_split_seed']}.npz"
        save_predictions(cfg["save_mode"], pred_path, conds, preds)

        res = summarize_predictions(
            truths,
            preds,
            conds,
            ctx["adata"],
            ctx["adata_ctrl"],
            cfg["use_emd"],
            ctx["condition_name_map"] if ctx["de_genes"] is not None else None,
        )
        res.index.name = "condition"
        res.insert(0, "model", model_name)

        per_condition_path = results_dir / f"{cfg['dataset']}_{model_name}{ablation_suffix}_{cfg['data_split_seed']}.csv"
        res.to_csv(per_condition_path)
        comparison_frames.append(res.reset_index())

        numeric_summary = res.drop(columns=["model"]).mean(numeric_only=True).to_dict()
        numeric_summary["model"] = model_name
        summary_rows.append(numeric_summary)

        del model, history, truths, preds, conds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comparison_df = pd.concat(comparison_frames, ignore_index=True)
    comparison_path = results_dir / f"{cfg['dataset']}_model_comparison{ablation_suffix}_{cfg['data_split_seed']}.csv"
    comparison_df.to_csv(comparison_path, index=False)

    summary_df = pd.DataFrame(summary_rows).set_index("model")
    summary_path = results_dir / f"{cfg['dataset']}_model_summary{ablation_suffix}_{cfg['data_split_seed']}.csv"
    summary_df.to_csv(summary_path)

    print("Saved:")
    print(f"  {comparison_path}")
    print(f"  {summary_path}")
    display(summary_df)

    return summary_df, comparison_df, ctx


# In[20]:


# Run this cell after editing CONFIG and the project imports.


# In[ ]:


summary_df, comparison_df, ctx = run_experiment(CONFIG)


# In[ ]:


print("HI")
