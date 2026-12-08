#!/bin/bash
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "CHAIN6_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage verify600 start" >> $L
. $W/venv/bin/activate; export HF_HOME=/workspace/hf
python verify600.py > $W/logs/verify600.nohup 2>&1
grep -q VERIFY600_DONE $W/logs/verify600.nohup && echo "$(date +%H:%M:%S) verify600 ok" >> $L || echo "$(date +%H:%M:%S) FAIL verify600" >> $L
echo "$(date +%H:%M:%S) CHAIN7_DONE" >> $L
