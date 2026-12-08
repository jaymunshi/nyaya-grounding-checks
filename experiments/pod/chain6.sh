#!/bin/bash
# eval4 rerun after the layer-name fix. Runs last so it has the GPU to itself.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "CHAIN5_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage eval4 rerun start" >> $L
bash run_all.sh eval4 > $W/logs/eval4b.nohup 2>&1
grep -q EVAL4_SCORE_DONE $W/logs/eval4b.nohup && echo "$(date +%H:%M:%S) eval4 ok" >> $L || echo "$(date +%H:%M:%S) FAIL eval4 rerun" >> $L
echo "$(date +%H:%M:%S) CHAIN6_DONE" >> $L
