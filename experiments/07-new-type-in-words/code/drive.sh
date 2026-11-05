#!/bin/zsh
# Runs NL-rerun sessions in rounds locally: NK, B, DC per round, each round after the last ended. Stops when the spend reaches SPEND_LIMIT.
# No round after LAST_START (epoch seconds). Never touches a session with a DONE file. Usage: nohup zsh drive.sh <last start epoch> > drive.log 2>&1 &
C=${0:A:h}; R=~/wsp-data/nl-rerun/sess; LAST=${1:-0}
for r in 1 2 3; do
  S=$(python3 -c "import sys; sys.path.insert(0,'$C'); import oai_nl; print(oai_nl.spent())")
  LIM=${SPEND_LIMIT:?set SPEND_LIMIT}
  if python3 -c "import sys; sys.exit(0 if $S > $LIM else 1)"; then echo "round $r not started: spent $S over $LIM"; break; fi
  if [ $LAST -gt 0 ] && [ $(date +%s) -gt $LAST ]; then echo "round $r not started: past the time limit"; break; fi
  echo "round $r start $(date) spent $S"
  for t in NK B DC; do
    d=$R/${t}_r$r; [ -f $d/DONE ] && continue
    python3 $C/nl_run.py $d > $d/run.log 2>&1 &
  done
  wait
  echo "round $r end $(date)"; tail -n 1 $R/*_r$r/run.log
done
echo "DRIVE DONE $(date)"
