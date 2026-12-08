#!/bin/bash
# After chain11: generic-prompt control for the prompted checker, then the all-checkers table.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf; PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
while pgrep -f "^bash chain1[01].sh" >/dev/null; do sleep 30; done
clean_gpu; echo "$(date +%H:%M:%S) stage verify600_generic start" >> $L
VERIFY_PROMPT=generic timeout 40m $PY verify600.py > $W/logs/verify600_generic.nohup 2>&1
grep -q VERIFY600_DONE $W/logs/verify600_generic.nohup && echo "$(date +%H:%M:%S) verify600_generic ok" >> $L || echo "$(date +%H:%M:%S) FAIL verify600_generic" >> $L
clean_gpu; $PY checkers600.py > $W/logs/checkers600.nohup 2>&1
echo "$(date +%H:%M:%S) CHAIN12_DONE" >> $L
