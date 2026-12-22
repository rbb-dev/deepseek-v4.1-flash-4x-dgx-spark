#!/bin/bash
# Records the store's committed traces again on the four Sparks (format: model/store_trace.h; pins: MANIFEST).
# Run on node1 with the engine stopped and the users on another route. Long: use systemd-run or nohup.
#   record.sh BIN [NAME...]    record the named traces (default: DEFAULT_SET; `all`: every one scripted)
#   record.sh finish STORE_CORE_TEST RECORDED_DIR [NAME...]
#                              host step, with store_core_test built from THIS tree: --rewrite, --blind, place, MANIFEST, then store_core_test whole
# BIN: the engine binary on node1 (main's build: the disk tier has the imager); it names DSGB10_STORE_TRACE.
#
# A recording is one engine start through engine-test.sh on a cold tag of its own, tr<HHMM><name> (COLD_CACHE=1, at most 48 GiB; a tag that
# has files is refused and the disk entry must say reuse=0), with DSGB10_STORE_TRACE=<out>/<name>/tr and DSGB10_STORE_CHECK=1 on every rank.
# The trace directory is made empty on all four first (a rank that cannot create it aborts). After the test (exit 0, no FAIL line) the engine
# is stopped, the four files are gathered and compared (store_trace_check.py same), rank 0's is made neutral (base=/store/rank0.<tag>) and
# gzipped, its header checked (imager=1 where a tier is open), its sha256 line written to <out>/traces/RECORDED.sha256; then the tag's files are
# removed and pico-ctl.sh tag-files must find none on any Spark. The kept test cache is never named.
# A failure stops and HOLDS (nothing restored): the state, the serve-again commands and a removal command for each tag left are printed.
# finish: --rewrite (the core follows the recording; its digests replace the engine's), --blind (adds o=), the file placed over the committed
# one (the old files are kept in <recorded>/finish/undo), its MANIFEST line replaced, then store_core_test whole.
#
# Environment: P (~/dsgb10), TESTDIR, TOKENS (~/dsgb10/testdata/tokens.npy), WORKERS, OUT (under ~/pico-traces/), CHK, SPILL, DISK_SHAPE and DISK_POOL
# (disk), FILL_PY, IMG_PY and MODEL (churn recordings). The installed pico-ctl.sh needs drop-tag and tag-files (engine-test.sh's cold run does too).
#
# DEFAULT_SET: cancel disk engram_lend image_link image_link_pass image_link_r1c lazy_window lazy_window_idle lines serve churn_images disk_full
# Also scripted, not run yet: disk_tight disk_r1c snap squeeze ssd fork factor resume room churn_rest0. Not scripted: kept_test crash_test image_store.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=$(cd "$HERE/../../.." && pwd)
P=${P:-$HOME/dsgb10}
TESTDIR=${TESTDIR:-$ENGINE/server/tests}
ET=${ET:-$TESTDIR/engine-test.sh}
CHK=${CHK:-$ENGINE/tools/store_trace_check.py}
TOKENS=${TOKENS:-$P/testdata/tokens.npy}
# the other three Sparks: WORKERS (addresses) with WUSER, or the fleet file's ssh names (USER@HOST)
if [ -z "${WORKERS:-}" ] && [ -r "$P/fleet.conf" ]; then
  WORKERS=$(sed -nE 's/^RANK[123]_SSH="?([^"#[:space:]]+).*/\1/p' "$P/fleet.conf" | tr '\n' ' ')
  case "$WORKERS" in *@*) WUSER=$(sed -E 's/@.*//' <<< "$WORKERS"); WORKERS=$(sed -E 's/[^ ]+@//g' <<< "$WORKERS");; esac
fi
WORKERS=${WORKERS:-} WUSER=${WUSER:-$(id -un)}
SOCK=$P/run/engine.sock
SPILL=${SPILL:-$P/spill}   # the disk tier's folder on every Spark (fleet.conf's RANK<r>_SPILL: the same path on all four)
KEPT_TAG=${KEPT_TAG:-test}  # the one kept test cache: never named here, never removed
MAX_TIER_GIB=48             # a temporary tag's tier is at most this many GiB
DEFAULT_SET="cancel disk engram_lend image_link image_link_pass image_link_r1c lazy_window lazy_window_idle lines serve churn_images disk_full"
SCRIPTED="$DEFAULT_SET disk_tight disk_r1c snap squeeze ssd fork factor resume room churn_rest0"
NOT_SCRIPTED="kept_test crash_test image_store"
SSHO=(-n -o BatchMode=yes -o ConnectTimeout=10)
FILL_PY=${FILL_PY:-$HOME/pico-traces/tools/ssd_fill.py}; IMG_PY=${IMG_PY:-$HOME/pico-traces/tools/c19_http.py}
HH=${HH:-$(date +%H%M)}

# ---------------------------------------------------------------------------------------------------- finish (the host step)
finish() {
  local sct=${1:-} src=${2:-} f in name rw bl sum failed=0
  shift 2 2> /dev/null || true
  [ -x "$sct" ] && [ -d "$src/traces" ] || { echo "usage: record.sh finish STORE_CORE_TEST RECORDED_DIR [NAME...]  (RECORDED_DIR holds traces/NAME.1.t1.gz)"; return 2; }
  # the replay reads the folder compiled into the binary: that must be this one
  [ "${TREE_CHECK:-1}" = 0 ] || grep -aqF "$HERE" "$sct" || { echo "finish: $sct was not built from this tree (its compiled-in traces folder is not $HERE): the replay would read another folder (TREE_CHECK=0 skips this check, e.g. when the tree is reached by a link)"; return 2; }
  local work=$src/finish names
  mkdir -p "$work"
  if [ $# -gt 0 ]; then names=$*; else names=$(cd "$src/traces" && ls ./*.1.t1.gz 2> /dev/null | sed -E 's#^\./(.*)\.1\.t1\.gz$#\1#'); fi
  [ -n "$names" ] || { echo "finish: no recording in $src/traces"; return 2; }
  : > "$work/MANIFEST.lines"
  mkdir -p "$work/undo"; [ -e "$work/undo/MANIFEST" ] || cp -p "$HERE/MANIFEST" "$work/undo/"  # a second finish keeps the first's originals
  for name in $names; do
    in=$src/traces/$name.1.t1.gz; rw=$work/$name.rewritten.1.t1.gz; bl=$work/$name.1.t1.gz
    [ -s "$in" ] || { echo "finish: $in missing"; return 2; }
    echo "== $name"
    rm -f "$rw" "$bl"   # nothing of an earlier run stands in for a step that wrote nothing
    "$sct" --rewrite "$in" "$rw" || { echo "finish: $name: the core does not follow the recording (--rewrite exit $?): nothing placed for it"; failed=1; continue; }
    "$sct" --blind "$rw" "$bl" || { echo "finish: $name: --blind exit $?: nothing placed for it"; failed=1; continue; }
    zcat "$bl" | grep -q '^D .* o=' || { echo "finish: $name: the placed file has no o= on its D lines"; failed=1; continue; }
    [ ! -e "$HERE/$name.1.t1.gz" ] || [ -e "$work/undo/$name.1.t1.gz" ] || cp -p "$HERE/$name.1.t1.gz" "$work/undo/"
    cp -p "$bl" "$HERE/$name.1.t1.gz"
    sum=$(sha256sum "$HERE/$name.1.t1.gz" | cut -d' ' -f1)
    echo "$sum  $name.1.t1.gz" >> "$work/MANIFEST.lines"
    python3 - "$HERE/MANIFEST" "$name.1.t1.gz" "$sum" <<'PY' || { echo "finish: $name: MANIFEST not updated"; failed=1; }
import re, sys
path, name, digest = sys.argv[1:4]
lines = open(path).read().split("\n")
hit = [i for i, l in enumerate(lines) if re.fullmatch(r"[0-9a-f]{64}  " + re.escape(name), l)]
if len(hit) > 1:
    sys.exit("MANIFEST names %s %d times" % (name, len(hit)))
new = "%s  %s" % (digest, name)
if hit:
    lines[hit[0]] = new
else:  # a new name goes after the last trace line (the index files' lines, if any, stay last)
    last = max([i for i, l in enumerate(lines) if re.fullmatch(r"[0-9a-f]{64}  \S+\.t1\.gz", l)] or [len(lines) - 2])
    lines.insert(last + 1, new)
open(path, "w").write("\n".join(lines))
PY
  done
  [ "$failed" = 0 ] || { echo "finish: a recording was not placed (above); the whole replay is not run"; return 1; }
  echo "== the whole store_core_test (unit rows, every trace of $HERE, coverage, controls)"
  "$sct" > "$work/replay.txt" 2>&1
  local rc=$?
  tail -5 "$work/replay.txt"
  echo "finish: store_core_test exit $rc (output $work/replay.txt); the MANIFEST lines placed: $work/MANIFEST.lines; to undo: cp -p $work/undo/* $HERE/ (or git checkout -- $HERE)"
  return $rc
}
if [ "${1:-}" = finish ]; then shift; finish "$@"; exit $?; fi

# ---------------------------------------------------------------------------------------------------- record
BIN=${1:-}
[ -n "$BIN" ] || { sed -n '2,/^set -u/{/^set -u/!p}' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
shift
OUT=${OUT:-$HOME/pico-traces/$(date +%m%d)-$HH}
mkdir -p "$OUT/traces" || { echo "cannot make $OUT"; exit 2; }
say() { echo "$(date +%T) $*" | tee -a "$OUT/window.log"; }
CUR=; LIVE_TAGS=
rm_tag_cmd() {  # shell text that removes one tag's files on a Spark (every file the engine makes for a tag; nothing else)
  local t=$1 d=$SPILL
  echo "rm -rf -- $d/rank?.$t.spill $d/rank?.$t.index $d/rank?.$t.index.new $d/rank?.$t.want $d/rank?.$t.want.new $d/server.$t.index $d/server.$t.index.new $d/ids.$t"
}
print_hold() {
  say "HELD, NOTHING RESTORED. Out dir: $OUT (log $OUT/window.log). Last recording in work: ${CUR:-none}."
  say "engine: $(systemctl --user is-active pico-engine 2> /dev/null | head -1); dsfront: $(systemctl --user is-active pico-front 2> /dev/null | head -1); installed binary md5 $(md5sum < "$P/bin/dsgb10_rank" 2> /dev/null | cut -c1-8) (BIN $(md5sum < "$BIN" 2> /dev/null | cut -c1-8))"
  say "pico.env: $(grep -E '^(ENGINE_ARGS|KEEP_GIB)=' "$P/pico.env" 2> /dev/null | sed -E 's#(--setenv DSGB10_[A-Z_]*KEY[^ ]*)#<key>#g' | cut -c1-900 | tr '\n' ' ')"
  say "serving copies: $(ls "$P/pico.env.serving" "$P/bin/dsgb10_rank.serving" 2> /dev/null | tr '\n' ' ')"
  say "by hand, to serve again: systemctl --user stop pico-front pico-engine; cp -p $P/pico.env.serving $P/pico.env; cp -p $P/bin/dsgb10_rank.serving $P/bin/dsgb10_rank; rm $P/pico.env.serving $P/bin/dsgb10_rank.serving $P/engine-test.held; systemctl --user start pico-engine pico-front"
  local t
  for t in $LIVE_TAGS; do
    say "by hand, tag $t's files on all four Sparks (this node, then ssh to each of $WORKERS): $(rm_tag_cmd "$t")"
  done
  say "by hand, the traces so far: ls -l $OUT/traces; then record.sh finish STORE_CORE_TEST $OUT"
}
stop_here() { say "STOP: $*"; print_hold; exit 1; }

# ---- the names
declare -A KNOWN=()
for n in $SCRIPTED; do KNOWN[$n]=1; done
if [ $# -eq 0 ]; then LIST=$DEFAULT_SET; else LIST=$*; fi
[ "$LIST" != all ] || LIST=$SCRIPTED
for n in $LIST; do
  case " $NOT_SCRIPTED " in *" $n "*) echo "record.sh: $n is not scripted here (two starts, or a fault build): record it by hand as its test's header says"; exit 2 ;; esac
  [ -n "${KNOWN[$n]:-}" ] || { echo "record.sh: unknown trace $n (scripted: $SCRIPTED)"; exit 2; }
done

# ---- inputs
for f in "$BIN" "$ET" "$CHK" "$TESTDIR/serve_test.py" "$TOKENS"; do [ -r "$f" ] || stop_here "input $f missing"; done
[ -x "$BIN" ] || stop_here "$BIN is not executable"
grep -aq "DSGB10_STORE_TRACE" "$BIN" || stop_here "$BIN does not name DSGB10_STORE_TRACE: not a build with the trace hooks"
if grep -q "DSGB10_STORE_TRACE" "$P/pico.env" 2> /dev/null && [ ! -e "$P/pico.env.serving" ]; then
  stop_here "pico.env already holds a trace setting and there is no serving copy: an earlier window left it; look first"
fi
for w in $WORKERS; do ssh "${SSHO[@]}" "$WUSER@$w" true || stop_here "no ssh to $w"; done
grep -q 'tag-files' "$P/bin/pico-ctl.sh" 2> /dev/null && grep -q 'drop-tag' "$P/bin/pico-ctl.sh" 2> /dev/null ||
  stop_here "$P/bin/pico-ctl.sh lacks tag-files or drop-tag (a cold run needs both): install -m 755 $(cd "$ENGINE/../.." && pwd)/deploy/pico-ctl.sh $P/bin/pico-ctl.sh"
case " $LIST " in *" churn_images "* | *" churn_rest0 "*)
  for f in "$FILL_PY" "$IMG_PY" "$P/api-key"; do [ -r "$f" ] || stop_here "a churn recording needs $f (FILL_PY, IMG_PY: stdlib clients placed on node1 by hand; the key is the front end's)"; done ;;
esac
say "window $HH: $LIST; BIN $(md5sum < "$BIN" | cut -c1-8); tests $TESTDIR; out $OUT"
say "reminder: the users must be on another route before this runs (engine-test.sh stops dsfront and the engine, and the recordings leave them stopped)"
say "free space before: node1 $(df -h "$HOME" | tail -1 | awk '{print $4}') $(for w in $WORKERS; do printf '%s %s ' "$w" "$(ssh "${SSHO[@]}" "$WUSER@$w" "df -h \$HOME | tail -1 | awk '{print \$4}'")"; done)"

# ---- helpers
elog() { echo "$P/logs/engine-${1%.py}.log"; }   # the rank 0 log engine-test.sh keeps for TEST.py (it follows the journal while that test runs)
tag_of() { local t="tr$HH${1//_/}"; echo "${t:0:32}"; }
# the trace directory <out>/<name>/tr, made empty on all four (the file number n counts from 1 in an empty directory)
prepare_dirs() {
  local d=$1 w
  mkdir -p "$d/tr" "$d/ranks" || stop_here "cannot make $d/tr"
  [ -z "$(ls -A "$d/tr")" ] || stop_here "$d/tr is not empty on this Spark"
  for w in $WORKERS; do ssh "${SSHO[@]}" "$WUSER@$w" "mkdir -p $d/tr && [ -z \"\$(ls -A $d/tr)\" ]" || stop_here "cannot make an empty $d/tr on $w"; done
}
bins_equal() {  # every Spark runs BIN (engine-test.sh installs it, pico-ctl.sh prepare copies it to the workers)
  local a w b; a=$(md5sum < "$BIN" | cut -c1-32)
  [ "$(md5sum < "$P/bin/dsgb10_rank" | cut -c1-32)" = "$a" ] || stop_here "node1's installed binary is not BIN"
  for w in $WORKERS; do
    b=$(ssh "${SSHO[@]}" "$WUSER@$w" 'md5sum < ~/dsgb10/bin/dsgb10_rank | cut -c1-32')
    [ "$b" = "$a" ] || stop_here "the binary on $w ($b) is not BIN ($a)"
  done
}
verdict() {  # NAME: the test's output file: no FAIL line
  if grep -Eq '^[[:space:]]*FAIL' "$OUT/$1.txt"; then stop_here "$1: the output has a FAIL line: $(grep -E '^[[:space:]]*FAIL' "$OUT/$1.txt" | head -3 | tr '\n' '|' | cut -c1-300)"; fi
}
# run NAME MAXCTX "ENGINE ARGS" "EXTRA --setenv ..." TIMEOUT TEST.py [TEST ARGS]: a start of the engine through engine-test.sh with the test, on the name's own tag
run() {
  local name=$1 maxctx=$2 args=$3 extra=$4 to=$5 test=$6; shift 6
  local d=$OUT/$name tag rc full left
  tag=$(tag_of "$name")
  [[ "$tag" =~ ^[a-z0-9_-]{1,32}$ ]] && [ "$tag" != service ] && [ "$tag" != "$KEPT_TAG" ] || stop_here "$name: tag '$tag' is not a temporary tag"
  CUR=$name
  left=$(tag_files "$tag"); rc=$?
  [ "$rc" != 1 ] || stop_here "$name: tag $tag has files or could not be read (pico-ctl.sh tag-files exit 1; nothing was started), it said: $(tr '\n' ';' <<< "$left" | cut -c1-300)"
  [ "$rc" = 0 ] || stop_here "$name: tag $tag could not be checked (pico-ctl.sh tag-files exit $rc): $(tr '\n' ';' <<< "$left" | cut -c1-300)"
  LIVE_TAGS="$LIVE_TAGS $tag"
  prepare_dirs "$d"
  CUR_ARGS=$args
  full="$args --disk-tag $tag --setenv DSGB10_STORE_TRACE=$d/tr --setenv DSGB10_STORE_CHECK=1${extra:+ $extra}"
  tier_ok "$full" || stop_here "$name: a tier of more than $MAX_TIER_GIB GiB in '$full'"
  say "== $name: $test $* | args '$args' | maxctx ${maxctx:-serving} | tag $tag | extra '${extra:-none}'"
  env -u TEST_DISK_GIB -u TEST_DISK_TAG COLD_CACHE=1 TESTDIR="$TESTDIR" TOKENS="$TOKENS" MAXCTX="$maxctx" timeout "$to" bash "$ET" "$BIN" "$full" "$test" "$@" 2>&1 | tee "$OUT/$name.txt"
  rc=${PIPESTATUS[0]}
  say "$name: $test exit $rc: $(grep -Ec '^[[:space:]]*FAIL' "$OUT/$name.txt") FAIL lines | $(tail -3 "$OUT/$name.txt" | tr '\n' ' ' | cut -c1-260)"
  [ "$rc" = 0 ] || stop_here "$name: the test exited $rc"
  verdict "$name"
  bins_equal
}
tag_files() {  # TAG: pico-ctl.sh reads each Spark's spill directory from the fleet file; exit 0: no file of the tag anywhere, 1: some, 2: a Spark not read
  bash "$P/bin/pico-ctl.sh" tag-files "$1" 2>&1
}
tier_ok() {  # the last --disk-gib of the arguments is at most MAX_TIER_GIB
  local g; g=$(grep -oE -- '--disk-gib [0-9.]+' <<< "$1" | tail -1 | cut -d' ' -f2)
  [ -z "$g" ] || awk -v g="$g" -v m="$MAX_TIER_GIB" 'BEGIN { exit !(g <= m) }'
}
# start_only NAME MAXCTX "ENGINE ARGS" "EXTRA": the start alone (engine-test.sh with a test that only needs the socket), for the tests that engine-test.sh cannot run
# (a subcommand first, or the front end's HTTP) and the recordings of several tests in one start
start_only() {
  local name=$1; shift
  mkdir -p "$OUT/stub"
  printf '%s\n' '#!/usr/bin/env python3' 'import os, sys' 'sys.exit(0 if os.path.exists(sys.argv[sys.argv.index("--socket") + 1]) else 1)' > "$OUT/stub/$name.py"
  TESTDIR_REAL=$TESTDIR; TESTDIR=$OUT/stub
  run "$name" "$1" "$2" "$3" 600 "$name.py"
  TESTDIR=$TESTDIR_REAL
}
# direct_soft NAME TIMEOUT SCRIPT ARGS...: a run whose verdict does not gate (<out>/<name>.txt); the engine must still be up
direct_soft() {
  local name=$1 to=$2 script=$3 rc; shift 3
  say "-- $name: $script $* (not gating)"
  timeout "$to" python3 "$TESTDIR/$script" "$@" 2>&1 | tee "$OUT/$name.txt"
  rc=${PIPESTATUS[0]}
  say "$name: $script exit $rc, $(grep -Ec '^[[:space:]]*FAIL' "$OUT/$name.txt") FAIL lines"
  [ -e "$SOCK" ] || stop_here "$name: the engine's socket is gone after $script"
}
# direct NAME TIMEOUT SCRIPT ARGS...: one more test against the engine the last start left up; its output is appended to <out>/<name>.txt
direct() {
  local name=$1 to=$2 script=$3 rc; shift 3
  say "-- $name: $script $*"
  timeout "$to" python3 "$TESTDIR/$script" "$@" 2>&1 | tee -a "$OUT/$name.txt"
  rc=${PIPESTATUS[0]}
  say "$name: $script exit $rc"
  [ "$rc" = 0 ] || stop_here "$name: $script exited $rc"
  verdict "$name"
}
# collect NAME [IMAGER]: the engine stopped (every rank closes its file), the four ranks' file of start 1 gathered, `same`, rank 0's file made neutral and gzipped,
# its header checked, its sha256 line written, the tag removed on all four. IMAGER=0: a start with no tier (imager=0 expected).
collect() {
  local name=$1 imager=${2:-1} d=$OUT/$1 tag r w f got rc g
  tag=$(tag_of "$name")
  CUR=$name
  systemctl --user stop pico-front pico-engine || stop_here "$name: the engine did not stop"
  cp "$d"/tr/store.rank0.*.t1 "$d/ranks/" 2> /dev/null
  got=$(ls "$d/tr" | sed -nE 's/^store\.rank0\.([0-9]+)\.t1$/\1/p' | sort -n | tr '\n' ' ')
  [ "$got" = "1 " ] || stop_here "$name: rank 0's trace files are numbers '$got', expected '1 ' (an extra or a missing start: journalctl --user -u pico-engine -b)"
  r=1; for w in $WORKERS; do
    scp -q -o BatchMode=yes "$WUSER@$w:$d/tr/store.rank$r.1.t1" "$d/ranks/" || stop_here "$name: rank $r's file could not be fetched from $w"
    r=$((r + 1))
  done
  for r in 0 1 2 3; do [ -s "$d/ranks/store.rank$r.1.t1" ] || stop_here "$name: rank $r's file is missing or empty"; done
  python3 "$CHK" same "$d"/ranks/store.rank[0-3].1.t1 > "$d/same.1.txt" 2>&1; rc=$?
  say "same $name: exit $rc: $(tail -1 "$d/same.1.txt" | cut -c1-200); $(wc -l < "$d/ranks/store.rank0.1.t1") lines, $(du -k "$d/ranks/store.rank0.1.t1" | cut -f1) KiB rank 0"
  [ "$rc" = 0 ] || stop_here "$name: the four ranks' files are not the same (see $d/same.1.txt)"
  say "$name: disk tier as recorded, ranks 0-3: $(for r in 0 1 2 3; do grep -m1 '^E [0-9]* disk ' "$d/ranks/store.rank$r.1.t1" | grep -oE 'bytes=[0-9]+' || echo none; done | tr '\n' ' ')(asked: $(grep -oE -- '--disk-gib [0-9.]+' <<< "$CUR_ARGS" | tail -1))"
  if [ "$imager" = 1 ] && ! grep -q '^E [0-9]* disk .* reuse=0' "$d/ranks/store.rank0.1.t1"; then
    stop_here "$name: the disk entry does not say reuse=0 ($(grep -m1 '^E [0-9]* disk ' "$d/ranks/store.rank0.1.t1" | grep -o 'reuse=[0-9]*')): the start reused a file, which a replay cannot follow"
  fi
  f=$OUT/traces/$name.1.t1.gz
  sed -E 's#base=[^ ]*/(rank[0-9]+\.)#base=/store/\1#g' "$d/ranks/store.rank0.1.t1" | gzip -9 -n > "$f"
  g=$(zcat "$f" | grep -o ' base=[^ ]*' | grep -vc ' base=/store/rank0\.' || true)
  [ "$g" = 0 ] || stop_here "$name: $g base= paths are not neutral after the rewrite"
  zcat "$f" | sed -n '2p' | grep -q "^geom rank=0 " || stop_here "$name: no geom line in the recording"
  if [ "$imager" = 1 ]; then
    zcat "$f" | sed -n '2p' | grep -q ' imager=1' || stop_here "$name: the recording's geom line has no imager=1: the engine that made it has no imager on this tier (not a build of main?)"
    zcat "$f" | grep -q '^E [0-9]* disk ' || stop_here "$name: the recording has no disk entry: no tier was open"
  fi
  say "trace $name.1.t1.gz: $(stat -c %s "$f") bytes; entries $(zcat "$f" | grep -c '^E '), image $(zcat "$f" | grep -c '^E [0-9]* image '), settle $(zcat "$f" | grep -c '^E [0-9]* settle '), save $(zcat "$f" | grep -c '^E [0-9]* save '), flush $(zcat "$f" | grep -c '^E [0-9]* flush ')"
  (cd "$OUT/traces" && sha256sum "$name.1.t1.gz") | tee -a "$OUT/traces/RECORDED.sha256"
  drop_tag "$tag"
}
drop_tag() {  # the temporary tag's files on all four Sparks, right after its recording; never the kept test cache nor the service tag
  local t=$1 w cmd out rc
  [[ "$t" =~ ^[a-z0-9_-]{1,32}$ ]] && [ "$t" != service ] && [ "$t" != "$KEPT_TAG" ] || stop_here "refusing to remove tag '$t'"
  cmd=$(rm_tag_cmd "$t")
  bash -c "$cmd"
  for w in $WORKERS; do ssh "${SSHO[@]}" "$WUSER@$w" "$cmd" || stop_here "tag $t could not be removed on $w"; done
  out=$(tag_files "$t"); rc=$?
  [ "$rc" = 0 ] || stop_here "files of tag $t are left (tag-files exit $rc) after the removal in $SPILL: $(tr '\n' ';' <<< "$out" | cut -c1-400)"
  say "tag $t removed on the four (none left on any Spark); free here: $(df -h "$HOME" | tail -1 | awk '{print $4}')"
  local x keep=; for x in $LIVE_TAGS; do [ "$x" = "$t" ] || keep="$keep $x"; done; LIVE_TAGS=$keep
}

# ---- the recordings. Each: the engine's settings, then the test with the arguments its header gives; the disk tier at most 48 GiB.
POISON="--setenv DSGB10_VMM_POISON=1"
# the serving settings (32 lines, a 4M window) are what the engine has when the arguments name neither; an engine-test.sh start adds ours after them (a later flag wins)
t_serve() {  # one start, the plain run and the --ced run, as the old recording had; the plain run needs an --exact engine, so its FAIL lines do not stop the window
  start_only serve "" "--disk-gib 48" ""
  direct_soft serve-plain 1500 serve_test.py --socket "$SOCK" --tokens "$TOKENS"
  direct serve 3000 serve_test.py --socket "$SOCK" --tokens "$TOKENS" --ced
  collect serve
}
t_lines() {  # 32 sessions live at once
  run lines "" "--slots 32 --disk-gib 48" "" 2400 lines_test.py --log "$(elog lines_test.py)"
  collect lines
}
t_cancel() {
  run cancel "" "--disk-gib 48" "" 1700 cancel_test.py
  collect cancel
}
t_engram_lend() {  # resize, then identity, in one start at the 4M window (engine-test.sh cannot run a test whose subcommand comes first)
  local w hosts=local f
  for w in $WORKERS; do hosts="$hosts $WUSER@$w"; done
  start_only engram_lend 4194304 "--disk-gib 48" ""
  # rank 0's journal while resize runs (engine-test.sh's own follower ended with its stub test): resize reads the engine's shrink proof
  # from it, which is counted and printed on rank 0 only and does not stop the change. `--since now` keeps nothing from before the follower
  # is up, so it is given FOLLOW_SETTLE s (2) to be following and must still be running before the first change; the EXIT trap and `timeout`
  # end it if this script stops first
  timeout 1260 journalctl --user -u pico-engine.service -f -o cat --since now > "$OUT/engram_lend/rank0.log" 2> /dev/null &
  f=$!
  # shellcheck disable=SC2064  # the pid is known now
  trap "kill $f 2> /dev/null" EXIT
  sleep "${FOLLOW_SETTLE:-2}"
  kill -0 "$f" 2> /dev/null || stop_here "engram_lend: the journal follower (journalctl --user -u pico-engine.service -f) is not running: resize could not read the engine's shrink proof"
  # shellcheck disable=SC2086  # the host list is words
  direct engram_lend 1200 engram_lend_test.py resize --socket "$SOCK" --hosts $hosts --sizes 2048,6912,4096 --log "$OUT/engram_lend/rank0.log"
  kill "$f" 2> /dev/null
  trap - EXIT
  direct engram_lend 1500 engram_lend_test.py identity --socket "$SOCK" --tokens "$TOKENS" --out-dir "$OUT/engram_lend/identity"
  collect engram_lend
}
t_lazy_window() {  # detail log: the test reads 'serve: req N factor 32 (window ...)'. A 4M start, the window of factor 32 opened by a long prompt; the engine's window-idle-s is off, so (d) and (e), which wait for the idle close, are not run
  run lazy_window 4194304 "--slots 4 --big-slots 0 --pool-free-gib 10 --disk-gib 48 --window-idle-s 0 --setenv DSGB10_LOG_DETAIL=1" "" 3000 lazy_window_test.py --log "$(elog lazy_window_test.py)" --only a,b,c
  collect lazy_window
}
t_lazy_window_idle() {  # the same with the engine's --window-idle-s 60 and the test's --idle-s 60: the close and the reopening are in the trace
  run lazy_window_idle 4194304 "--slots 4 --big-slots 0 --pool-free-gib 10 --disk-gib 48 --window-idle-s 60 --setenv DSGB10_LOG_DETAIL=1" "" 3000 lazy_window_test.py --log "$(elog lazy_window_test.py)" --only a,b,c,d,e --idle-s 60
  collect lazy_window_idle
}
link() {  # NAME: image_link_test.py on its header's settings (the test's header: --slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1, MAXCTX=200000)
  run "$1" 200000 "--slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1" "" 1500 image_link_test.py --log "$(elog image_link_test.py)"
  collect "$1"
}
t_image_link() { link image_link; }
t_image_link_pass() { link image_link_pass; }
t_image_link_r1c() { link image_link_r1c; }
t_disk() {  # (2,600 s: two fillers of 69,900 positions, about 21 s each, before each of the 12 turns, besides the start and the turns) the compare arm (the spill path `disk` stands for) on the test header's spilling server: 1 line, MAXCTX=70000; DISK_POOL=304000 for the
  # 93-number pool. DISK_SHAPE=w2: the old start (4 lines, 110000 positions) with the tight arm, the same recipe as disk_tight (the compare arm needs one line)
  if [ "${DISK_SHAPE:-header}" = header ]; then
    run disk 70000 "--slots 1 --big-slots 0 --snap-every 4096 --pool-tokens ${DISK_POOL:-240000} --disk-gib 32" "" 2600 disk_test.py --out "$OUT/disk/spill.json" --log "$(elog disk_test.py)"
  else
    run disk 110000 "--slots 4 --big-slots 0 --pool-tokens 110000 --disk-gib 32" "" 1500 disk_test.py --arm tight
  fi
  collect disk
}
t_disk_full() {  # the tier of 1 GiB filled by conversations of 60,000 positions: 15 to 26 MiB a rank each, so 80 pass it at the least (the test stops at the first drop)
  run disk_full 100000 "--slots 2 --big-slots 0 --snap-every 4096 --pool-tokens 250000 --disk-gib 1" "" 2400 disk_full_test.py --log "$(elog disk_full_test.py)" --conversations 80
  collect disk_full
}
t_churn() {  # NAME EXTRA: an agent-like load through dsfront with images beside it: the store sized to 10M positions at a 1M window, 24 conversations of 150,000 positions
  # fill it one after another (FILL_PY), then 6 churn clients run for 10 minutes (churn_test.py); beside the fill an image client (IMG_PY) starts 360 s in and runs 240 s with 12 images
  # a request. FILL_PY: --base --key-file --model --n --tokens --par, one line a conversation. IMG_PY SECONDS: text agents and image requests through dsfront (IMG_K images a
  # request; it reads the key from ~/dsgb10/api-key itself). Both are stdlib python on node1, not part of this tree: the default places are ~/pico-traces/tools/.
  local name=$1 extra=$2 d=$OUT/$1 fill=$FILL_PY img=$IMG_PY model=${MODEL:-deepseek-v4.1-flash-1017}
  local base=http://127.0.0.1:8000 key=$P/api-key t0 h rows pc rc_fill rc_churn rc_img
  t0=$(date '+%Y-%m-%d %H:%M:%S')
  start_only "$name" 1048576 "--pool-tokens 10000000 --disk-gib 48 --setenv DSGB10_LOG_DETAIL=1" "$extra"
  systemctl --user start pico-front || stop_here "$name: dsfront did not start"
  for _ in $(seq 1 120); do h=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$base/health"); [ "$h" = 200 ] && break; sleep 1; done
  [ "$h" = 200 ] || stop_here "$name: dsfront's /health answers ${h:-nothing}"
  python3 - "$key" "$base" "$model" <<'PY' || stop_here "$name: dsfront does not list the model $model (MODEL=...)"
import json, sys, urllib.request
key, base, model = sys.argv[1:4]  # the key is read from its file here and goes on no command line
rq = urllib.request.Request(base + "/v1/models", headers={"Authorization": "Bearer " + open(key).readline().split()[0]})
ids = [m.get("id") for m in json.load(urllib.request.urlopen(rq, timeout=10)).get("data", [])]
sys.exit(0 if model in ids else "models listed: %s" % ids)
PY
  rows=
  for _ in $(seq 1 45); do rows=$(journalctl --user -u pico-engine --since "$t0" -o cat | grep 'serve: prefill rows:' | tail -1); case "$rows" in *"rows: held"*) break ;; esac; sleep 2; done
  say "$name: the start's last row-set line: ${rows:-none}"
  case "$rows" in *"rows: held"*) ;; *) say "$name: the row set is not held on this start (the recording is then of a store without it; the run goes on)" ;; esac
  ( python3 "$fill" --base "$base" --key-file "$key" --model "$model" --n 24 --tokens 150000 --par 1 > "$d/fill.txt" 2>&1; echo $? > "$d/fill.rc"
    python3 "$TESTDIR/churn_test.py" --base "$base" --key-file "$key" --model "$model" --clients 6 --minutes 10 > "$d/churn.txt" 2>&1; echo $? > "$d/churn.rc" ) &
  pc=$!
  sleep 360
  IMG_K=12 NOIMG=0 timeout 600 python3 "$img" 240 > "$d/images.txt" 2>&1; rc_img=$?
  wait "$pc"
  rc_fill=$(cat "$d/fill.rc" 2> /dev/null); rc_churn=$(cat "$d/churn.rc" 2> /dev/null)
  say "$name: fill exit ${rc_fill:-?}: $(tail -1 "$d/fill.txt" | cut -c1-160); churn exit ${rc_churn:-?}: $(grep -m1 '^churn:' "$d/churn.txt" | cut -c1-140); images exit $rc_img"
  [ "${rc_fill:-1}" = 0 ] && [ "${rc_churn:-1}" = 0 ] && [ "$rc_img" = 0 ] || stop_here "$name: a load exited non-zero (see $d/fill.txt, churn.txt, images.txt)"
  grep -q '^churn:' "$d/churn.txt" || stop_here "$name: churn_test.py printed no summary line"
  collect "$name"
}
t_churn_images() { t_churn churn_images ""; }
t_churn_rest0() { t_churn churn_rest0 "--setenv DSGB10_REST_UNITS=0"; }   # no copy at a request's end, so a short consumer copies: clean_some records
# the rest: the recipes of the earlier recording runs, their arguments read against the tests as they are
t_disk_tight() { run disk_tight 110000 "--slots 4 --big-slots 0 --pool-tokens 110000 --disk-gib 32" "" 1500 disk_test.py --arm tight; collect disk_tight; }
t_disk_r1c() { run disk_r1c 70000 "--slots 1 --big-slots 0 --snap-every 4096 --pool-tokens 304000 --disk-gib 32" "" 2600 disk_test.py --out "$OUT/disk_r1c/spill.json" --log "$(elog disk_test.py)"; collect disk_r1c; }
t_snap() { run snap "" "--disk-gib 48" "" 1700 snap_test.py --ced; collect snap; }
t_squeeze() { run squeeze 1048576 "--slots 4 --big-slots 0 --pool-tokens 1507328 --disk-gib 32" "$POISON" 1700 squeeze_test.py --n 300000 --agents 4; collect squeeze; }
t_ssd() { run ssd 1048576 "--slots 4 --big-slots 0 --pool-tokens 1507328 --disk-gib 32 --ssd-flush-s 2" "$POISON" 1700 ssd_test.py --log "$(elog ssd_test.py)" --flush-s 2; collect ssd; }
t_fork() { run fork "" "--slots 32 --big-slots 0 --pool-tokens 21004288 --disk-gib 48" "$POISON" 1700 fork_test.py --log "$(elog fork_test.py)"; collect fork; }
t_factor() { run factor 4194304 "--slots 4 --big-slots 0 --pool-free-gib 10 --disk-gib 48" "" 3000 factor_test.py --log "$(elog factor_test.py)"; collect factor; }
t_resume() { run resume 1048576 "--slots 2 --big-slots 0 --pool-tokens 2241331 --disk-gib 0" "" 1700 resume_test.py --ctx 100000 --new 400; collect resume 0; }
t_room() { run room 1048576 "--slots 4 --big-slots 0 --pool-tokens 1808793 --disk-gib 0" "" 1700 room_test.py; collect room 0; }

for n in $LIST; do "t_$n"; done
CUR=
python3 "$CHK" coverage "$OUT"/*/ranks/store.rank0.*.t1 > "$OUT/coverage.txt" 2>&1
say "coverage of this run's rank 0 files (only these recordings, not the whole set): $(tail -1 "$OUT/coverage.txt" | cut -c1-300)"
say "RECORDED AND SAME: $(ls "$OUT/traces" | tr '\n' ' ')"
print_hold
