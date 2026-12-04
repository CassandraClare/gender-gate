#!/bin/bash
# live progress + estimates for the single long run (CT-K); usage: bash circuits/k2x_eta.sh JOBID
cd ~/gender-gate; now=$(date +%s); echo "now $(date +%H:%M)"
J=$1; NM=(att678_xl); TOT=(5500); EVAL=35   # eval takes about 35 min
for t in 0; do
  f=ct-k2x_$J.out; n=${NM[$t]}
  [ -f $f ] || { echo "$n: no log yet"; continue; }
  grep -q "== done" $f && { echo "$n: DONE"; continue; }
  grep -q FAILED $f && { echo "$n: $(grep FAILED $f)"; continue; }
  if grep -q "^mask" $f; then
    parts=$(grep -oE "^(facts|wikitext|winobias|split) " $f | tr -d ' ' | tr '\n' ' ')
    echo "$n: training done, evaluating (parts done: ${parts:-none}); whole eval about $EVAL min"; continue
  fi
  l=$(grep "^step " $f | tail -1); [ -z "$l" ] && { echo "$n: loading / first step not printed yet"; continue; }
  s=$(echo "$l" | awk '{print $2}'); e=$(echo "$l" | awk '{print $NF}' | tr -d s)
  left=$(awk -v s=$s -v e=$e -v T=${TOT[$t]} 'BEGIN{printf "%.0f", (T-s)*e/s/60}')
  fin=$(date -d "@$((now + (left + EVAL) * 60))" +%H:%M)
  echo "$l" | awk -v n=$n -v s=$s -v e=$e -v T=${TOT[$t]} -v left=$left -v fin=$fin '{
    printf "%-12s step %d/%d (%.0f%%)  %.1f s/step  consistency KL %s  retention KL %s  train left %d min  all done ~%s\n", n, s, T, 100*s/T, e/s, $4, $8, left, fin}'
  grep "^held-out" $f | tail -1 | sed "s/^/    /" | cut -c1-160
done
