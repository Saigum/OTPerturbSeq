#!/usr/bin/env bash
set -euo pipefail
cd /scratch/saigum/DistributedscNOT
/usr/bin/env CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/generated_configs/replogle_rpe1_essential_baseline.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/logs/baseline.log 2>&1
/usr/bin/env CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled WANDB_DISABLED=true /home2/saigum/envs/gts/bin/python main.py --config_path /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/generated_configs/replogle_rpe1_essential_retrieval.yaml > /scratch/saigum/DistributedscNOT/benchmark_runs/otgenepert_vs_retrieval_v3/replogle_rpe1_essential/logs/retrieval.log 2>&1
