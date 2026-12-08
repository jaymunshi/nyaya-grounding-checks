#!/bin/bash
# MiniCheck third try (punkt_tab now downloaded). Runs last so eval4/verify600 are not delayed.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "CHAIN7_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage minicheck3 start" >> $L
export HF_HOME=/workspace/hf PATH=$W/venv-mc/bin:$PATH
timeout 3h python minicheck_ragtruth.py > $W/logs/minicheck3.nohup 2>&1
grep -q "\"bacc_best\"" $W/logs/minicheck3.nohup && echo "$(date +%H:%M:%S) minicheck3 ok" >> $L || echo "$(date +%H:%M:%S) FAIL minicheck3" >> $L
echo "$(date +%H:%M:%S) CHAIN8_DONE" >> $L
