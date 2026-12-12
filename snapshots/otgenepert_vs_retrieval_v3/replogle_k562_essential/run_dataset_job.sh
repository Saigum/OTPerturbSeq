#!/usr/bin/env bash
set -euo pipefail
cd /scratch/saigum/DistributedscNOT
/usr/bin/env CUDA_VISIBLE_DEVICES=3 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_k562_essential/generated_configs/replogle_k562_essential_baseline.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_k562_essential/logs/baseline.log 2>&1
/usr/bin/env CUDA_VISIBLE_DEVICES=3 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_k562_essential/generated_configs/replogle_k562_essential_retrieval.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_k562_essential/logs/retrieval.log 2>&1
