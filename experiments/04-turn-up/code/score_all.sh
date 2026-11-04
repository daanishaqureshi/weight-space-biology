#!/bin/zsh
# After the session: the edit on 4,000 test cells, on the 2,000 practice cells, and 3 twins on 1,000 test cells each. One at a time on the 2070.
E=~/wsp-data/edit; PY=python; SRC=~/wsp-repo/src/edit; ED=$E/sess/${1:-astra_turnup}/work/edited; N=${2:-turnup}; C=$SRC; cd $SRC
for i in 1 2 3; do $PY twins.py $ED $E/twins/${N}_$i $((20261110+i)) || exit 1; done
$PY $C/practice_edit.py $N $ED || exit 1
$PY $C/eval_edit.py $N $ED 500 || exit 1
for i in 1 2 3; do $PY $C/eval_edit.py ${N}_twin$i $E/twins/${N}_$i 125 || exit 1; done
echo SCORE_DONE
