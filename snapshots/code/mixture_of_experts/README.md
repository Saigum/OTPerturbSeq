# Mixture of Experts

This folder collects the current bucketed mixture-of-experts work for perturbation prediction.

## Files

- [bucketed_moe_model.py](</home/saigum/Desktop/DistributedscNOT/mixture of experts/bucketed_moe_model.py>)
  Main bucketed MoE implementation and LLM-embedding clustering utility.
- [pcnet_flexible_model.py](</home/saigum/Desktop/DistributedscNOT/mixture of experts/pcnet_flexible_model.py>)
  PCNet residual model that was added as a graph-aware comparison model.
- [ot-gene-pert-run.ipynb](</home/saigum/Desktop/DistributedscNOT/mixture of experts/ot-gene-pert-run.ipynb>)
  Notebook with the experiment wiring, config, feature construction, and model builders.

## Method

The goal is to generalize to unseen perturbation genes by routing through shared functional buckets rather than memorizing gene identity.

The pipeline is:

1. Start from perturbation-gene LLM embeddings.
2. Cluster those embeddings into `K` functional buckets.
3. For each perturbation gene, keep:
   - a hard bucket assignment
   - a soft bucket membership vector
   - the learned bucket centroid
4. For a perturbation set, aggregate the member genes into:
   - a perturbation latent `pert_ctx`
   - a bucket profile over the `K` buckets
   - a centroid summary derived from the bucket profile
5. Use the aggregated bucket profile to route over `K` experts.
6. Mix expert outputs into a single residual prediction for perturbed expression.

This gives shared learning across genes that land in similar embedding-defined functional regions, which is the main reason to prefer this over a plain gene-ID-conditioned model.

## Model structure

The main implementation is `BucketedMoEPertNet`.

Key components:

- `cluster_llm_embeddings(...)`
  Uses `KMeans` on `gene_llm` to produce hard labels, soft memberships, and centroids.
- `pert_adapters`
  Maps each enabled perturbation embedding source into a shared perturbation latent space.
- `gene_weight_net`
  Learns which perturbed genes matter most inside a perturbation set.
- `embs_weight_net`
  Learns how to combine multiple embedding sources.
- `router`
  Consumes:
  - control-state latent
  - perturbation latent
  - bucket-profile latent
    and outputs expert weights.
- `experts`
  One MLP expert per bucket.

The current model predicts:

`output = control_expression + mixed_expert_delta`

## Routing modes

The notebook exposes several routing modes through `CONFIG["bucket_routing_mode"]`:

- `soft`
  Learned softmax over experts from the router.
- `hard`
  Learned top-1 expert from the router.
- `topk`
  Learned sparse routing over the top `k` experts.
- `bucket_soft`
  Use the clustered bucket profile directly as the expert mixture.
- `bucket_hard`
  Use the dominant bucket directly.

Recommended starting point:

- `bucket_routing_mode = "soft"`
- `bucket_num_buckets = 12`
- `bucket_top_k = 2`

## Notebook integration

The notebook now:

1. Loads `gene_llm` as before.
2. Clusters `gene_llm` during feature construction.
3. Stores:
   - `bucket_soft_assignments`
   - `bucket_hard_assignments`
   - `bucket_centroids`
4. Builds `BucketedMoEPertNet` from those artifacts.
5. Runs it alongside:
   - `ModelFlexibleEmbs`
   - `PCNetFlexibleEmbs`

## Why this is a different archetype

`ModelFlexibleEmbs` is a direct conditional predictor.

`BucketedMoEPertNet` is different in two ways:

- it routes through functional buckets derived from the perturbation embeddings
- it learns response archetypes via experts instead of using a single global predictor

That makes it a better fit if the aim is unseen-gene perturbation generalization with shared functional structure.

## Suggested first experiments

Run these first:

1. `bucket_num_buckets in {8, 12, 16, 24}`
2. `bucket_routing_mode in {"bucket_soft", "soft", "topk"}`
3. Keep `ModelFlexibleEmbs` in the comparison set for every run.

What to watch:

- `pert_r2`
- `pert_mse`
- `pert_emd`
- `pert_r2_de`
- `pert_mse_de`
- `pert_emd_de`

If `pert_r2_de` improves but `pert_emd` stays weak, the next likely bottleneck is the loss, not the routing idea.

## Next useful additions

- router entropy regularization
- expert load-balancing loss
- bucket interpretation export
  - top genes per bucket
  - GO enrichment per bucket
- bucket construction using `LLM + PCNet features` instead of LLM alone
