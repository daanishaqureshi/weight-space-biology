#!/bin/bash
#SBATCH --job-name=zeroshot-prep
#SBATCH --output=/scratch/wsp/zero-shot-model/zero-shot/logs/prep_%j.log
#SBATCH --partition=GPU
#SBATCH --account=LAB
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=3:00:00
# Sentences only. Held-out donors and types leave the gene universe here.
W=/scratch/wsp/zero-shot-model/zero-shot; C=$W/code; PY=~/.conda/envs/transformers4.57.3/bin/python
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 DC_DIR=/scratch/wsp/zero-shot-model/code
date; hostname
$PY $C/zs.py prep --h5ad /scratch/wsp/zero-shot-model/raw/global.h5ad --out $W/data || { echo "PREP FAILED"; exit 1; }
$PY $C/zs.py practice --data $W/data --runs $W/runs || { echo "PRACTICE FAILED"; exit 1; }
echo "PREP OK"; date
exit 0
