#!/usr/bin/env bash
set -euo pipefail
cd /scratch/saigum/DistributedscNOT
/usr/bin/env CUDA_VISIBLE_DEVICES=2 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/norman/generated_configs/norman_baseline.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/norman/logs/baseline.log 2>&1
/usr/bin/env CUDA_VISIBLE_DEVICES=2 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/norman/generated_configs/norman_retrieval.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/norman/logs/retrieval.log 2>&1
