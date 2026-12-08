#!/bin/bash
# After verify600: eval4 rerun, then MiniCheck. Each stage gets a timeout and starts on a clean GPU.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
until grep -q "CHAIN7_DONE" $L; do sleep 30; done
clean_gpu
echo "$(date +%H:%M:%S) stage eval4 rerun2 start" >> $L
timeout 2h bash run_all.sh eval4 > $W/logs/eval4c.nohup 2>&1
grep -q EVAL4_SCORE_DONE $W/logs/eval4c.nohup && echo "$(date +%H:%M:%S) eval4 ok" >> $L || echo "$(date +%H:%M:%S) FAIL eval4 rerun2" >> $L
clean_gpu
echo "$(date +%H:%M:%S) stage minicheck3 start" >> $L
export HF_HOME=/workspace/hf PATH=$W/venv-mc/bin:$PATH
timeout 90m python minicheck_ragtruth.py > $W/logs/minicheck3.nohup 2>&1
grep -q "\"bacc_best\"" $W/logs/minicheck3.nohup && echo "$(date +%H:%M:%S) minicheck3 ok" >> $L || echo "$(date +%H:%M:%S) FAIL minicheck3" >> $L
clean_gpu
echo "$(date +%H:%M:%S) ALL_DONE" >> $L
