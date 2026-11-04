#!/bin/bash
#SBATCH --job-name=zeroshot
#SBATCH --output=/scratch/wsp/zero-shot-model/zero-shot/logs/zs_%j.log
#SBATCH --partition=GPU
#SBATCH --account=LAB
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=5:00:00
# Trains (restartable from last.pt), appends the empty row, then serves forward passes and the frozen scoring until STOP or the wall limit.
W=/scratch/wsp/zero-shot-model/zero-shot; C=$W/code; PY=~/.conda/envs/transformers4.57.3/bin/python
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 DC_DIR=/scratch/wsp/zero-shot-model/code
date; hostname; nvidia-smi -L; rm -f $W/spool/STOP
( set -e
  [ -s $W/runs/all_trained_14m_s1234/train.json ] || $PY $C/zs.py train --data $W/data --runs $W/runs
  [ -s $W/runs/plus/plus.safetensors ] || $PY $C/zs.py extend --data $W/data --runs $W/runs
  $PY $C/zs.py serve --data $W/data --runs $W/runs --spool $W/spool )
echo "STAGES EXIT $?"; date
exit 0
