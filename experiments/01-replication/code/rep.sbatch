#!/bin/bash
#SBATCH --account=LAB
#SBATCH --partition=GPU
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=5:50:00
#SBATCH --job-name=wsp-rep
#SBATCH --output=/scratch/wsp/wsp/logs/%x-%j.out
set -u
W=/scratch/wsp/wsp; Q=/scratch/wsp/qwen27; R=$W/rep; cd $R
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$Q/vllm_cache XDG_CACHE_HOME=$Q/xdg TRITON_CACHE_DIR=$Q/triton
export PYTHONPATH=$W/pylib MATHVERIFY_PKGS=$W/pylib
PY=$Q/venv129/bin/python; PORT=$((18000 + SLURM_JOB_ID % 1000))
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for ARM in ${ARMS:-base edited randdir}; do
  [ -s out/$ARM.done ] && continue
  $Q/venv129/bin/vllm serve $W/arms/$ARM --served-model-name m --host 127.0.0.1 --port $PORT --max-model-len 36000 --language-model-only --dtype bfloat16 --gpu-memory-utilization 0.90 --max-num-seqs 96 > logs_$ARM.$SLURM_JOB_ID.txt 2>&1 &
  S=$!
  for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 5; done
  rm -f out/$ARM.jsonl
  $PY run_arm.py $ARM $W/arms/$ARM $W/data/math500_n${N:-200}.jsonl out/$ARM.jsonl $PORT | tee out/$ARM.done
  kill $S; wait $S 2>/dev/null; sleep 5
done
exit 0
