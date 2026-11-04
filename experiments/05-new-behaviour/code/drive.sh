#!/bin/zsh
# Runs the edit sessions in rounds locally: one per type, each round after the last has ended. Stops starting rounds at the cap or after LAST_START (epoch seconds), and never touches a session with a DONE file.
# Usage: nohup zsh drive.sh <last start epoch> > drive.log 2>&1 &
C=${0:A:h}; R=~/wsp-data/zero-shot/sess; Z=$C/..; LAST=${1:-0}
for r in 1 2 3; do
  S=$(python3 -c "import sys; sys.path.insert(0,'$C'); import oai_zs; print(oai_zs.spent())"); CAP=$(cat $Z/cap.txt)
  if python3 -c "import sys; sys.exit(0 if $S >= $CAP else 1)"; then echo "round $r not started: spent $S"; break; fi
  if [ $LAST -gt 0 ] && [ $(date +%s) -gt $LAST ]; then echo "round $r not started: past the time limit"; break; fi
  echo "round $r start $(date) spent $S"
  for t in B NK DC; do
    d=$R/${t}_r$r
    [ -f $d/DONE ] && continue
    python3 $C/zs_run.py $d > $d/run.log 2>&1 &
  done
  wait
  echo "round $r end $(date)"; cat $R/*_r$r/run.log | tail -6
done
echo "DRIVE DONE $(date)"
exit 0
