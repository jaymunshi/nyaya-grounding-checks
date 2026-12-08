#!/bin/bash
# After chain.sh: run the 4-arm eval only if the pre-registered gate passed.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "CHAIN_DONE\|FAIL" $L; do sleep 30; done
if grep -q 'GATE: "gate": "PASS"' $L; then
  echo "$(date +%H:%M:%S) stage eval4 start (gate passed)" >> $L
  bash run_all.sh eval4 > $W/logs/eval4.nohup 2>&1
  grep -q EVAL4_SCORE_DONE $W/logs/eval4.nohup && echo "$(date +%H:%M:%S) eval4 ok" >> $L || echo "$(date +%H:%M:%S) FAIL eval4" >> $L
else
  echo "$(date +%H:%M:%S) eval4 skipped (gate did not pass or chain failed)" >> $L
fi
echo "$(date +%H:%M:%S) ALL_DONE" >> $L
