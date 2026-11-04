#!/bin/bash
#SBATCH --account=LAB
#SBATCH --partition=GPU
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=5:50:00
#SBATCH --job-name=wsp-bio
#SBATCH --output=/scratch/wsp/wsp/logs/%x-%j.out
set -u
W=/scratch/wsp/wsp; export W HF_HOME=$W/hf HF_HUB_OFFLINE=1 PYTHONPATH=$W/pylib
cd $W/src
for S in $SCRIPTS; do ~/.conda/envs/transformers4.57.3/bin/python $S; done; exit 0
