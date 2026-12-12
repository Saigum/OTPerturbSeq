"""Torch model classes extracted from source neural_ot/models.py; see provenance/code_manifest.json."""
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch import Tensor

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
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in :class:`~torch.nn.Transformer`.
        """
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

class PotentialNetwork(torch.nn.Module):
    def __init__(self, input_dim:int,
                  hidden_dim:int, nhead:int=8, dropout:bool=True,
                  return_attn:bool=False):
        super().__init__()
        self.ngenes = input_dim
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)
        
        # Takes 1 scalar per gene -> hidden_dim
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn
        # Batch First = True is crucial for (Batch, Seq, Feat) inputs
        self.encoder = TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, batch_first=True,
            return_attn=False
        )
        self.decoder = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, hidden_dim // 2)),
            nn.GELU(),
            spectral_norm(nn.Linear(hidden_dim // 2, 1))
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)

        # Combine decoded per-gene evidence with global dispersion-aware statistics.
        self.potential = spectral_norm(nn.Linear(input_dim, 1))
        self.global_potential = nn.Sequential(
            spectral_norm(nn.Linear((2 * hidden_dim) + 2, hidden_dim)),
            nn.GELU(),
            nn.Dropout(0.1 if dropout else 0.0),
            spectral_norm(nn.Linear(hidden_dim, 1)),
        )

    def forward(self, x):
        batch_size = x.shape[0]
        raw_x = x
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        
        # 3. Transformer
        encoded,_ = self.encoder(x) # (B, G, H)
        
        # 4. Decode per gene
        decoded = self.dropout(self.decoder(encoded)).squeeze(-1) # (B, G)

        pooled_mean = encoded.mean(dim=1)
        pooled_std = torch.sqrt(encoded.var(dim=1, unbiased=False) + 1e-6)
        raw_stats = torch.stack(
            [
                raw_x.mean(dim=1),
                torch.sqrt(raw_x.var(dim=1, unbiased=False) + 1e-6),
            ],
            dim=1,
        )
        global_features = torch.cat([pooled_mean, pooled_std, raw_stats], dim=1)

        local_score = self.potential(decoded).squeeze(-1)
        global_score = self.global_potential(global_features).squeeze(-1)
        return local_score + global_score

class PotentialNetworkv2(torch.nn.Module):
    def __init__(self, input_dim:int,
                  hidden_dim:int, nhead:int=8, dropout:bool=True,
                  return_attn:bool=False):
        super().__init__()
        self.ngenes = input_dim
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)
        
        # Takes 1 scalar per gene -> hidden_dim
        self.expr_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.return_attn = return_attn
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        ) 
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        
        # Final projection from all genes to 1 scalar potential
        self.potential = nn.Linear(input_dim, 1)
    def forward(self,x):
        batch_size = x.shape[0]
        x = self.layer_norm(x) # (B, G)
        
        # 1. Expand X for expr_encoder: (B, G) -> (B, G, 1)
        x_reshaped = x.unsqueeze(-1)
        expr_emb = self.expr_encoder(x_reshaped) # (B, G, H)
        
        # 2. Add Gene Identity
        gene_ids = torch.arange(self.ngenes, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids) # (B, G, H)
        
        x = pos_emb + expr_emb
        # 4. Decode per gene
        x = self.dropout(self.decoder(x)) # (B, G, 1)
        x = x.squeeze(-1) # (B, G)
        
        # 5. Global Potential
        return self.potential(x).squeeze(-1)

class TransportMap(torch.nn.Module):
    def __init__(self, input_dim:int, hidden_dim:int, nhead:int=8,
                  dropout:bool=True, output_dim:int=None,
                  return_attn:bool=False,max_num_perts:Optional[int]=None):
        super().__init__()
        self.input_dim = input_dim # This includes ZDIM!
        self.ngenes = output_dim ## this is the actual number of genes, assuming you're outputting in the expresssion space.
        self.output_dim = output_dim # The actual gene count
        
        self.gene_identity = nn.Embedding(input_dim, hidden_dim)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=input_dim)

        if max_num_perts is not None:
            self.pert_identity = nn.Embedding(max_num_perts, hidden_dim) 
        else:
            self.pert_identity = nn.Embedding(input_dim, hidden_dim) 
        ## numperts is hypothetically and can at max be numgenes
        ## additionally the gene_identity is there 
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
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            # Project back to scalar gene expression
            nn.Linear(hidden_dim * 2, 1) 
        )
        self.dropout = nn.Dropout(0.1 if dropout else 0.0)
        

    def forward(self, x, pert_num,return_attn:bool=False):
        # x is (Batch, Genes + ZDim)
        batch_size = x.shape[0]
        x = self.layer_norm(x)

        ## biasing the values initially with the learnable perturbation embedding
        x_reshaped = x.unsqueeze(-1) 
        expr_emb = self.expr_encoder(x_reshaped)
        
        gene_ids = torch.arange(self.input_dim, device=x.device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)
        pert_embs = self.pert_identity(pert_num) ## batch_size, HiddenDim

        # tensor_shape(pos_emb)
        # tensor_shape(expr_emb)
        # tensor_shape(pert_embs)
        x = pos_emb + expr_emb + pert_embs.unsqueeze(1) # Batch,numgenes,hidden_dim, i can broadcast middle dim
        ## of pert_emb so its b,n,d + b,1,d
        

        x,attn_weights = self.encoder(x) ## attn_weights will be None if return_attn is False
        
        # Output: (B, G+Z, 1)
        x = self.dropout(self.decoder(x)).squeeze(-1)
        
        # Slice off the Z-dimension part, keep only real genes
        if self.output_dim:
            if self.return_attn:
                return x[:, :self.output_dim], attn_weights
            else:
                return x[:, :self.output_dim]
        
        if self.return_attn:
            return x, attn_weights
        else:
            return x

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

class AIDOCellPotentialNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        foundation_dim: int = 128,
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.foundation_dim = foundation_dim

        # Distill full expression profiles into the pretrained single-cell
        # foundation representation stored in adata.obsm["X_aido_cell"].
        self.input_norm = nn.LayerNorm(input_dim)
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, head_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim * 2, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, foundation_dim),
        )
        self.backbone_norm = nn.LayerNorm(foundation_dim)

        self.head = nn.Sequential(
            spectral_norm(nn.Linear(foundation_dim + 2, head_hidden_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(head_hidden_dim, head_hidden_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            spectral_norm(nn.Linear(head_hidden_dim // 2, 1)),
        )
        self.expression_residual = spectral_norm(nn.Linear(input_dim, 1))

    def encode_expression(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        foundation = self.backbone(x)
        return self.backbone_norm(foundation)

    def freeze_backbone(self) -> None:
        self.backbone.eval()
        self.backbone_norm.eval()
        for module in (self.backbone, self.backbone_norm):
            for param in module.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for module in (self.backbone, self.backbone_norm):
            module.train()
            for param in module.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        foundation = self.encode_expression(x)
        raw_stats = torch.stack(
            [
                x.mean(dim=1),
                torch.sqrt(x.var(dim=1, unbiased=False) + 1e-6),
            ],
            dim=1,
        )
        features = torch.cat([foundation, raw_stats], dim=1)
        potential = self.head(features).squeeze(-1)
        potential = potential + self.expression_residual(self.input_norm(x)).squeeze(-1)
        if return_hidden:
            return potential, foundation
        return potential

class FiLMPotentialNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        nhead: int = 8,
        n_chunks: int = 16,
        dropout: bool = True,
        return_attn: bool = False,
        film_scale: float = 0.1,
    ):
        super().__init__()

        assert hidden_dim % nhead == 0, "hidden_dim must be divisible by nhead"

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_chunks = n_chunks
        self.return_attn = return_attn
        self.film_scale = film_scale

        # pad input so every feature is used in chunking
        self.padded_dim = math.ceil(input_dim / n_chunks) * n_chunks
        self.chunk_size = self.padded_dim // n_chunks
        self.h3_dim = hidden_dim // 2

        self.input_norm = nn.LayerNorm(input_dim)

        # project each chunk independently: (chunk_size -> hidden_dim)
        self.chunk_proj = spectral_norm(nn.Linear(self.chunk_size, hidden_dim))
        self.context_attn = nn.MultiheadAttention(
            hidden_dim,
            nhead,
            batch_first=True,
            dropout=0.1 if dropout else 0.0,
        )
        self.context_norm = nn.LayerNorm(hidden_dim)

        # FiLM params:
        # fc1: gamma,beta -> hidden_dim each
        # fc2: gamma,beta -> hidden_dim each
        # fc3: gamma,beta -> hidden_dim//2 each
        film_dim = 4 * hidden_dim + 2 * self.h3_dim

        self.film_generator = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.GELU(),
            nn.Linear(hidden_dim, film_dim),
        )

        # nice initialization: start near plain MLP
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

        self.fc1 = spectral_norm(nn.Linear(input_dim, hidden_dim))
        self.fc2 = spectral_norm(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = spectral_norm(nn.Linear(hidden_dim, self.h3_dim))
        self.out = spectral_norm(nn.Linear(self.h3_dim, 1))

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(self.h3_dim)
        self.drop = nn.Dropout(0.1 if dropout else 0.0)

    def forward(self, x):
        x_n = self.input_norm(x)  # (B, input_dim)
        B = x_n.shape[0]

        # ---- context path ----
        if self.padded_dim > self.input_dim:
            x_pad = F.pad(x_n, (0, self.padded_dim - self.input_dim))
        else:
            x_pad = x_n

        chunks = x_pad.view(B, self.n_chunks, self.chunk_size)  # (B, n_chunks, chunk_size)
        tokens = F.gelu(self.chunk_proj(chunks))                # (B, n_chunks, hidden_dim)

        ctx, attn = self.context_attn(
            tokens, tokens, tokens,
            need_weights=self.return_attn,
            average_attn_weights=False,
        )
        ctx = self.context_norm(tokens + ctx)
        ctx_pooled = ctx.mean(dim=1)  # (B, hidden_dim)

        # keep FiLM gentle at initialization / during early training
        film_params = self.film_scale * torch.tanh(self.film_generator(ctx_pooled))

        sizes = [
            self.hidden_dim, self.hidden_dim,
            self.hidden_dim, self.hidden_dim,
            self.h3_dim, self.h3_dim
        ]
        g1, b1, g2, b2, g3, b3 = torch.split(film_params, sizes, dim=-1)

        # ---- main path ----
        h = self.fc1(x_n)
        h = self.norm1(h * (1.0 + g1) + b1)
        h = self.drop(F.gelu(h))

        h = self.fc2(h)
        h = self.norm2(h * (1.0 + g2) + b2)
        h = self.drop(F.gelu(h))

        h = self.fc3(h)
        h = self.norm3(h * (1.0 + g3) + b3)
        h = self.drop(F.gelu(h))

        out = self.out(h).squeeze(-1)

        if self.return_attn:
            return out, attn
        return out

class TransportMapHyperNet(TransportMapAttn):
  
 
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        nhead: int = 8,
        dropout: bool = True,
        output_dim: int | None = None,
        return_attn: bool = False,
        max_num_perts: int | None = None,
        perturbation_embeddings: torch.Tensor | None = None,
        freeze_pert_gradients: bool = False,
        hyper_hidden_dim: int | None = None,
    ):
        super().__init__(
            input_dim, hidden_dim, nhead, dropout, output_dim,
            return_attn, max_num_perts,
        )
 
        self.hidden_dim = hidden_dim

        self.expr_encoder = nn.Parameter(torch.randn(input_dim, hidden_dim))
 
        if perturbation_embeddings is not None:
            self.perturbation_embeddings: nn.Parameter = nn.Parameter(
                perturbation_embeddings
            )
            if freeze_pert_gradients:
                self.perturbation_embeddings.requires_grad = False
        else:
            self.perturbation_embeddings: nn.Parameter = nn.Parameter(
                torch.randn(input_dim, hidden_dim)
            )
 
        embedding_size: int = self.perturbation_embeddings.shape[-1]
 
        # ------------------------------------------------------------------
        # Shared trunk: maps encoded + expression features → hidden_dim.
        # This replaces the first half of the old concatenation decoder.
        # Input size is hidden_dim (encoder output) + hidden_dim (expr_emb),
        # because we no longer concatenate the perturbation embedding here.
        # ------------------------------------------------------------------
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
 
        # ------------------------------------------------------------------
        # Hypernetwork H: perturbation embedding → (W, b) for the final
        # gene-wise linear map  R^{hidden_dim} → R^1.
        #
        # Output size = hidden_dim (weights) + 1 (bias) = hidden_dim + 1.
        # We use a 2-layer MLP with SiLU activations as in the paper.
        # ------------------------------------------------------------------
        hyper_h = hyper_hidden_dim if hyper_hidden_dim is not None else hidden_dim
        self.hyper_out_dim = hidden_dim + 1          # W: hidden_dim, b: 1
        self.hypernetwork = nn.Sequential(
            nn.Linear(embedding_size, hyper_h),
            nn.SiLU(),
            nn.Linear(hyper_h, self.hyper_out_dim),  # generates W and b
        )
 

        if hasattr(self, "decoder"):
            del self.decoder
 

 
    # -----------------------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        pert_num: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.shape[0]
        device = x.device
        ctrl_expr = x
 
        # ------------------------------------------------------------------
        # 1. Layer-normalise input and build per-gene expression embeddings.
        # ------------------------------------------------------------------
        x_norm = self.layer_norm(x)                                     # (B, G+noise)
        expr_emb = torch.einsum("bg,gh->bgh", x_norm, self.expr_encoder)
        # expr_emb: (B, input_dim, hidden_dim)
 
        # ------------------------------------------------------------------
        # 2. Positional (gene identity) embeddings + noise padding.
        # ------------------------------------------------------------------
        ## sets-style architecture 
        gene_ids = torch.arange(self.ngenes, device=device).expand(batch_size, -1)
        pos_emb = self.gene_identity(gene_ids)                          # (B, ngenes, H)
 
        noise_dim = self.input_dim - self.ngenes
        noise_vectors = torch.randn(batch_size, noise_dim, self.hidden_dim,
                                    device=device)
        pos_emb = torch.cat([pos_emb, noise_vectors], dim=1)            # (B, input_dim, H)
 
        # ------------------------------------------------------------------
        # 3. Attention encoder over gene tokens.
        # ------------------------------------------------------------------
        encoder_input = pos_emb + expr_emb                              # (B, input_dim, H)
        encoded_features, attn_weights = self.encoder(encoder_input)   # (B, input_dim, H)
 
        # ------------------------------------------------------------------
        # 4. Shared trunk: concat encoded + expression features, project.
        # ------------------------------------------------------------------
        trunk_input = torch.cat([encoded_features, expr_emb], dim=-1)  # (B, G, 2H)
        h = self.trunk(trunk_input)                                     # (B, G, H)
 
        # ------------------------------------------------------------------
        # 5. Hypernetwork: generate per-sample (W, b) from pert embedding.
        #
        #    W : (B, hidden_dim)   — weight vector for the gene-wise dot
        #    b : (B, 1)            — scalar bias
        #
        #    Final gene-wise output: y_g = h_g · W + b  (scalar per gene)
        #    which is equivalent to a Linear(hidden_dim → 1) whose
        #    parameters differ for every perturbation condition.
        # ------------------------------------------------------------------
        gene_indices = pert_num.view(-1).long()                         # (B,)
        pert_embs = self.perturbation_embeddings[gene_indices]          # (B, emb_size)
 
        hyper_params = self.hypernetwork(pert_embs)                     # (B, H+1)
        W = hyper_params[:, : self.hidden_dim]                          # (B, H)
        b = hyper_params[:, self.hidden_dim :]                          # (B, 1)
 
        # Expand W and b over the gene dimension and apply.
        # h: (B, input_dim, H);  W: (B, H) → (B, 1, H) for broadcast
        W_exp = W.unsqueeze(1)                                          # (B, 1, H)
        b_exp = b.unsqueeze(1)                                          # (B, 1, 1)
        gene_out = (h * W_exp).sum(dim=-1, keepdim=True) + b_exp       # (B, input_dim, 1)
        gene_out = gene_out.squeeze(-1)                                 # (B, input_dim)
 
        # ------------------------------------------------------------------
        # 6. Optional dropout + residual skip (same as TransportMapAttnv2).
        # ------------------------------------------------------------------
        gene_out = self.dropout(gene_out)
        output = gene_out + ctrl_expr                                   # residual
 
        # ------------------------------------------------------------------
        # 7. Slice to output_dim if requested.
        # ------------------------------------------------------------------
        if self.output_dim:
            output = output[:, : self.output_dim]
 
        if self.return_attn or return_attn:
            return output, attn_weights
        return output
 
    # -----------------------------------------------------------------------
    # Utility — identical to TransportMapAttnv2.get_perturbation_embeddings
    # -----------------------------------------------------------------------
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
