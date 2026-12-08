#!/bin/bash
# After chain13: MiniCheck third judge on the eval arms (fixed spawn guard), eval6 post-hoc re-judge.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf; PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
while pgrep -f "^bash chain1[0-4].sh" >/dev/null; do sleep 30; done
clean_gpu; echo "$(date +%H:%M:%S) stage minicheck_arms2 start" >> $L
PATH=$W/venv-mc/bin:$PATH timeout 40m $W/venv-mc/bin/python minicheck_arms.py > $W/logs/minicheck_arms2.nohup 2>&1
grep -q MC_ARMS_DONE $W/logs/minicheck_arms2.nohup && echo "$(date +%H:%M:%S) minicheck_arms2 ok" >> $L || echo "$(date +%H:%M:%S) FAIL minicheck_arms2" >> $L
clean_gpu; echo "$(date +%H:%M:%S) stage eval6_rejudge start" >> $L
timeout 1h $PY eval6_rejudge.py > $W/logs/eval6_rejudge.nohup 2>&1
grep -q REJUDGE_DONE $W/logs/eval6_rejudge.nohup && echo "$(date +%H:%M:%S) eval6_rejudge ok" >> $L || echo "$(date +%H:%M:%S) FAIL eval6_rejudge" >> $L
clean_gpu; echo "$(date +%H:%M:%S) CHAIN15_DONE" >> $L
