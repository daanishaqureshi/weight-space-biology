#!/bin/zsh
S=~/wsp-data/edit/sess; E=~/wsp-data/edit; PY=python; cd ~/wsp-repo/src/edit
$PY eval_edit.py astra_repair $S/astra_repair/work/edited 500
$PY eval_edit.py astra_lesion $S/astra_lesion/work/edited 500
$PY eval_depth.py astra_lesion $S/astra_lesion/work/edited 100
$PY eval_edit.py fable_repair $S/fable_repair/work/edited 500
for i in 1 2 3; do $PY eval_edit.py astra_repair_twin$i $E/twins/astra_repair_$i 125; $PY eval_edit.py fable_repair_twin$i $E/twins/fable_repair_$i 125; done
echo EVALS_DONE
