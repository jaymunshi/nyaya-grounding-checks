#!/bin/bash
# Runs the stages back to back on the pod; stops at the first failure. Log: /workspace/nyaya/logs/chain.log
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
say(){ echo "$(date +%H:%M:%S) $*" | tee -a $L; }
say "chain start; waiting for bf16 download"
until grep -q "DL_DONE" $W/logs/dl_bf16.nohup 2>/dev/null; do
  grep -q "Error\|Traceback" $W/logs/dl_bf16.nohup 2>/dev/null && { say "FAIL download"; exit 1; }
  sleep 20
done
say "download done"
for st in smoke extract heads; do
  say "stage $st start"
  bash run_all.sh $st > $W/logs/$st.nohup 2>&1
  case $st in
    smoke)   grep -q SMOKE_OK $W/logs/$st.nohup || { say "FAIL smoke"; exit 1; } ;;
    extract) grep -q "^DONE .*hs_test" $W/logs/$st.nohup || { say "FAIL extract"; exit 1; } ;;
    heads)   grep -q '"gate"' $W/logs/$st.nohup || { say "FAIL heads"; exit 1; }
             say "GATE: $(grep -o '"gate": "[A-Z]*"' $W/logs/$st.nohup)" ;;
  esac
  say "stage $st ok: $(tail -1 $W/logs/$st.nohup)"
done
say "stage minicheck start"
bash run_all.sh minicheck > $W/logs/minicheck.nohup 2>&1
grep -q '"bacc_best"' $W/logs/minicheck.nohup && say "minicheck ok: $(tail -1 $W/logs/minicheck.nohup)" || say "FAIL minicheck"
say "CHAIN_DONE"
