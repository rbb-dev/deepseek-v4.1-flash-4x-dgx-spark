#!/bin/bash
# How often a call reads its weights
#   gemv_fills.sh WQ_TIME MOE_FILLS [ROWS..]  (root; NCU: ncu)
set -u
W=${1:?the wq_time program} E=${2:?the moe_fills program} NCU=${NCU:-ncu} bad=0
shift 2
(($#)) || set -- 24 32 48 64 80 96 112 128
fills() {  # KERNELS, LAUNCHES A CALL, PER CENT, the program
  local re=$1 per=$2 band=$3 o calls need got n
  shift 3
  o=$("$NCU" --cache-control none --clock-control none --kernel-name "regex:$re" --metrics lts__d_sectors_fill_sysmem.sum,lts__d_sectors_fill_device.sum "$@" 2>&1)
  read -r calls need < <(sed -nE 's/.*: ([0-9]+) calls, each needs ([0-9]+) KB.*/\1 \2/p' <<< "$o")
  n=$(grep -c -- '- 1 pass' <<< "$o")
  if [[ -z ${need:-} || $n != $((calls * per)) ]] || grep -qE '[0-9]+ passes' <<< "$o"; then echo "FAIL ${*:2}: no count, or more than one pass"; bad=1; return; fi
  got=$(grep -oE 'fill_(sysmem|device)\.sum +sector +[0-9,]+' <<< "$o" | awk -v c="$calls" '{gsub(",", "", $3); s += $3} END {printf "%.0f", s * 32 / 1000 / c}')
  if ((got * 100 >= need * (100 - band) && got * 100 <= need * (100 + band))); then echo "ok   ${*:2}: $got KB of $need"; else echo "FAIL ${*:2}: $got KB of $need"; bad=1; fi
}
for r; do
  for s in wq_b wq_b+ix wo_b engram; do fills 'k_gemv_fp8_r[gmps]' 1 3 "$W" fills "$r" "$s"; done
  fills 'k_gemv_fp8_r[gmps]' 1 10 "$W" fills "$r" wq_a+wkv
  ((r > 96)) || fills 'k_gemv_fp8_r[gmps]' 1 3 "$W" fills "$r" main_proj
done
for r; do fills 'k_moe_(up|down)_' 2 3 "$E" rows "$r"; done
exit $bad
