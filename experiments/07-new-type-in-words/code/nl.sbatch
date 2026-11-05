#!/bin/bash
#SBATCH --job-name=nlrerun
#SBATCH --output=/scratch/wsp/nl-rerun/logs/nl_%j.log
#SBATCH --partition=GPU
#SBATCH --account=LAB
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4:00:00
# Serves forward passes and the frozen scoring until STOP or the wall limit. MODE=selftest runs the check and exits.
W=/scratch/wsp/nl-rerun; PY=~/.conda/envs/transformers4.57.3/bin/python
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
date; hostname; nvidia-smi -L; rm -f $W/spool/STOP
if [ "$MODE" = selftest ]; then $PY $W/code/nl.py serve --selftest; else $PY $W/code/nl.py serve; fi
echo "EXIT $?"; date
