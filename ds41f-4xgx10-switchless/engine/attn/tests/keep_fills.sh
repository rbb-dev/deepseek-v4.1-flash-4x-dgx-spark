#!/bin/bash
# Does a kept stream stay in the L2, and is it let go of?
#   keep_fills.sh FUSED_TESTS [ROWS]  (root; NCU: ncu's path)
# One counter a run, nothing else on the GPU
set -u
T=${1:?the fused_tests program} R=${2:-64} NCU=${NCU:-ncu}
declare -A K
for m in never kept released; do
  o=$("$NCU" --cache-control none --clock-control none --kernel-name regex:hc_pre --metrics lts__d_sectors_fill_sysmem.sum,lts__d_sectors_fill_device.sum "$T" keep-fills "$R" $m 48 2>&1)
  [[ $o == *"- 1 pass"* && $o != *"2 passes"* ]] || { echo "FAIL $m: no count, or more than one pass"; exit 1; }
  K[$m]=$(grep -oE 'fill_(sysmem|device)\.sum +sector +[0-9,]+' <<< "$o" | awk '{gsub(",", "", $3); v[NR] = $3} END {s = 0; for (i = NR - 3; i <= NR; ++i) s += v[i]; print int(s * 32 / 1000)}')
done
all=$((2 * R * 40960 / 1000)) bad=0
say() { if (($2)); then echo "ok   $1"; else echo "FAIL $1"; bad=1; fi; }
say "never kept: ${K[never]} of $all KB come back" $((K[never] >= 2 * K[kept]))
say "kept: ${K[kept]} KB" $((K[kept] * 10 <= all * 4))
say "let go of: ${K[released]} KB" $((K[released] * 10 >= all * 9))
exit $bad
