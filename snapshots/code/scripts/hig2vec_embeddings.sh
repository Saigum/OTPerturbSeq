#!/bin/bash
#SBATCH --job-name=hig2vec_embeddings       # Job name
#SBATCH --nodes=1                    # Request 1 node
#SBATCH --ntasks=1                   # Request 1 task (adjust if needed)
#SBATCH --cpus-per-task=27           # Request 22 CPUs for the task
#SBATCH --gres=gpu:3                 # Request 4 GPUs
#SBATCH --time=48:00:00              # Set max runtime to 48 hours
#SBATCH --nodelist=gnode076         # Specify the node list
#SBATCH --output=BATCH_job.out     # Standard output and error log
#SBATCH --error=BATCH_job.err

source ~/envs/gts/bin/activate
cd /scratch/saigum/DistributedscNOT/

torchrun --standalone --nproc-per-node=3 distributed_main.py  --config_path configs/hig2vec_embeddings.yaml