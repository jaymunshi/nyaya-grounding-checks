#!/bin/bash
# MiniCheck retry (needed `ninja` on PATH for vLLM's kernel JIT). Runs after chain4 so it has the GPU to itself.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
$W/venv-mc/bin/pip install -q ninja
until grep -q "CHAIN4_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage minicheck retry start" >> $L
export HF_HOME=/workspace/hf PATH=$W/venv-mc/bin:$PATH
python minicheck_ragtruth.py > $W/logs/minicheck2.nohup 2>&1
grep -q '"bacc_best"' $W/logs/minicheck2.nohup && echo "$(date +%H:%M:%S) minicheck ok" >> $L || echo "$(date +%H:%M:%S) FAIL minicheck retry" >> $L
echo "$(date +%H:%M:%S) CHAIN5_DONE" >> $L
