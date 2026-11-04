#!/bin/bash
# Runs on gpu-host. Forward server on an RTX 2070, everything in /dev/shm.
cd /dev/shm/wsp; SNAP=$(ls -d /dev/shm/wsp/hf/hub/models--vandijklab--C2S-Pythia-410m-cell-type-prediction/snapshots/*/ | head -1)
rm -f spool/READY spool/STOP
SPOOL=/dev/shm/wsp/spool SNAP=$SNAP VOCAB=/dev/shm/wsp/vocab.json BS=6 PYTHONPATH=/dev/shm/wsp/py HF_HOME=/dev/shm/wsp/hf HF_HUB_OFFLINE=1 setsid nohup systemd-run --user --scope -q -p MemoryMax=14G python fwd.py >> fwd.log 2>&1 < /dev/null &
