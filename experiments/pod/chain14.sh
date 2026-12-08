#!/bin/bash
# Nyāya at the input layer (eval6). Runs after chain12, before the finance rerun (chain13 waits for this chain).
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf; PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
while pgrep -f "^bash chain1[012].sh" >/dev/null; do sleep 30; done
clean_gpu; echo "$(date +%H:%M:%S) stage eval6 start" >> $L
timeout 3h $PY eval6.py > $W/logs/eval6.nohup 2>&1
grep -q EVAL6_DONE $W/logs/eval6.nohup && echo "$(date +%H:%M:%S) eval6 ok" >> $L || echo "$(date +%H:%M:%S) FAIL eval6" >> $L
clean_gpu; echo "$(date +%H:%M:%S) stage minicheck_arms start" >> $L
PATH=$W/venv-mc/bin:$PATH timeout 40m $W/venv-mc/bin/python minicheck_arms.py > $W/logs/minicheck_arms.nohup 2>&1
grep -q MC_ARMS_DONE $W/logs/minicheck_arms.nohup && echo "$(date +%H:%M:%S) minicheck_arms ok" >> $L || echo "$(date +%H:%M:%S) FAIL minicheck_arms" >> $L
clean_gpu; echo "$(date +%H:%M:%S) CHAIN14_DONE" >> $L
