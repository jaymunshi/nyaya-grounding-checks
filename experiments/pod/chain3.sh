#!/bin/bash
# After chain2: prompted-verification baseline with the 27B model.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "ALL_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage verify27b start" >> $L
. $W/venv/bin/activate; export HF_HOME=/workspace/hf
python verify27b.py > $W/logs/verify27b.nohup 2>&1
grep -q VERIFY27B_DONE $W/logs/verify27b.nohup && echo "$(date +%H:%M:%S) verify27b ok" >> $L || echo "$(date +%H:%M:%S) FAIL verify27b" >> $L
echo "$(date +%H:%M:%S) CHAIN3_DONE" >> $L
