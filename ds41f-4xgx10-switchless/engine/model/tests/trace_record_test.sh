#!/bin/bash
# traces/record.sh on stubs (host only: no Spark, no ssh, no engine): what it asks of engine-test.sh for each recording (the temporary tag, the trace
# directory, the tier of at most 48 GiB, the test and its arguments), that it gathers, compares and makes neutral the four ranks' files, writes the sha256
# line, removes the tag after a good recording and keeps it, with the state printed, after a bad one, refuses what it must, and that `finish` places a
# rewritten recording and its MANIFEST line only when the core followed it. The files the stubs write are a committed imager trace copied four times.
# Command: trace_record_test.sh   (exit 0: every check passes; needs bash, python3, gzip)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
TRACES=$HERE/traces
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
fails=0 checks=0
ok() { checks=$((checks + 1)); if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; fails=$((fails + 1)); fi; }
has() { grep -qE -- "$1" "$2" 2> /dev/null; }   # has PATTERN FILE

# ---- the sandbox: HOME, the installation, the stub commands
export HOME=$W/home
P=$HOME/dsgb10
mkdir -p "$P/bin" "$P/run" "$P/logs" "$P/spill" "$P/testdata" "$W/bin" "$W/tests" "$W/et"
printf 'engine DSGB10_STORE_TRACE\n' > "$W/BIN"; chmod +x "$W/BIN"
: > "$P/testdata/tokens.npy"
: > "$P/run/engine.sock"
cat > "$P/bin/pico-ctl.sh" <<'EOF3'
#!/bin/bash
# the installed pico-ctl.sh as far as record.sh asks: drop-tag, tag-files TAG (exit 0: no file of the tag on any Spark, 1: some)
[ "$1" = tag-files ] || exit 2
t=$2; n=0
for d in "$HOME/dsgb10/spill" "$HOME/other-spill"; do
  for f in "$d"/rank?."$t".* "$d"/server."$t".* "$d"/ids."$t"; do [ -e "$f" ] && { echo "pico-ctl: tag $t: files in $d: $(basename "$f")"; n=1; }; done
done
exit $n
EOF3
chmod +x "$P/bin/pico-ctl.sh"
: > "$P/spill/rank0.test.spill"   # the kept test cache: it must survive everything
for t in serve cancel lines disk disk_full image_link lazy_window engram_lend snap; do  # the tests: they only say they were called
  cat > "$W/tests/${t}_test.py" <<'EOF2'
#!/usr/bin/env python3
import os, sys
open(os.environ["FAKE_CALLS"], "a").write(os.path.basename(sys.argv[0]) + " " + " ".join(sys.argv[1:]) + "\n")
if os.environ.get("FAKE_FAIL_LINE") or (os.environ.get("FAKE_CED_FAILS") and "--ced" in sys.argv) or (os.environ.get("FAKE_PLAIN_FAILS") and "--ced" not in sys.argv):
    print("  FAIL: a check")
    sys.exit(1)
sys.exit(int(os.environ.get("FAKE_TEST_EXIT", "0")))
EOF2
done
cat > "$W/bin/ssh" <<'EOF'
#!/bin/bash
# ssh [-n] [-o X]... HOST COMMAND: the command runs here (the Sparks share this sandbox)
while [ $# -gt 0 ]; do case $1 in -n) shift ;; -o) shift 2 ;; *) break ;; esac; done
shift
exec bash -c "$*"
EOF
cat > "$W/bin/scp" <<'EOF'
#!/bin/bash
args=(); while [ $# -gt 0 ]; do case $1 in -q) shift ;; -o) shift 2 ;; *) args+=("$1"); shift ;; esac; done
src=${args[0]#*:}
exec cp "$src" "${args[1]}"
EOF
cat > "$W/bin/systemctl" <<'EOF'
#!/bin/bash
echo "systemctl $*" >> "$FAKE_LOG"
case $* in *is-active*) echo inactive; exit 3 ;; esac
exit 0
EOF
cat > "$W/bin/journalctl" <<'EOF'
#!/bin/bash
# the follower: stays up until it is killed (its pid is kept so that a leftover can be found), or dies at once (FAKE_JOURNAL_DEAD)
echo "JOURNALCTL $*" >> "$FAKE_CALLS"
echo $$ >> "$FAKE_CALLS.pids"
[ -z "${FAKE_JOURNAL_DEAD:-}" ] || exit 1
exec sleep 600
EOF
chmod +x "$W/bin/ssh" "$W/bin/scp" "$W/bin/systemctl" "$W/bin/journalctl"
# engine-test.sh: installs BIN, writes the four ranks' files into the trace directory of its arguments, makes the tag's file, runs nothing else
cat > "$W/et/engine-test.sh" <<EOF
#!/bin/bash
BIN=\$1 ARGS=\$2 TEST=\$3
echo "ET \$TEST | \$ARGS | maxctx=\${MAXCTX:-} | \$*" >> "$W/calls.log"
echo "COLD \$TEST \${COLD_CACHE:-unset}" >> "$W/calls.log"
[ "\${COLD_CACHE:-}" = 1 ] || { echo "engine-test: ARGS name --disk-tag of their own, but every test runs on the one kept test cache: COLD_CACHE=1; nothing touched"; exit 2; }
cp -p "\$BIN" "$P/bin/dsgb10_rank"
dir=\$(grep -oE 'DSGB10_STORE_TRACE=[^ ]+' <<< "\$ARGS" | cut -d= -f2)
tag=\$(grep -oE -- '--disk-tag [a-z0-9_-]+' <<< "\$ARGS" | cut -d' ' -f2)
[ -d "\$dir" ] || { echo "no trace dir \$dir"; exit 3; }
for r in 0 1 2 3; do
  zcat "$TRACES/disk_tight.1.t1.gz" | sed -E "s#^geom rank=0 #geom rank=\$r #; s#base=/store/rank0\\.[^ ]*#base=$P/spill/rank\$r.\$tag#" > "\$dir/store.rank\$r.1.t1"
  [ -z "\${NO_IMAGER:-}" ] || sed -i -E '2s/ imager=1//' "\$dir/store.rank\$r.1.t1"
done
[ -z "\${FAKE_DIFF:-}" ] || sed -i '5d' "\$dir/store.rank2.1.t1"   # a rank whose file lost a line
[ -z "\${FAKE_REUSE:-}" ] || sed -i -E 's/^(E [0-9]+ disk .* )reuse=0/\1reuse=1/' "\$dir"/store.rank?.1.t1   # a start that reused a file
[ -z "\${FAKE_OTHER_DIR:-}" ] || { mkdir -p "$HOME/other-spill"; touch "$HOME/other-spill/rank1.\$tag.spill"; }   # a worker whose spill directory is another
touch "$P/spill/rank0.\$tag.spill" "$P/spill/rank0.\$tag.index"
[ -z "\${FAKE_FAIL_TAG:-}" ] || [[ "\$tag" != *\$FAKE_FAIL_TAG ]] || { echo "the test failed"; exit 1; }
[ -z "\${FAKE_FAIL_LINE:-}" ] || echo "  FAIL: a check"
echo "engine-test: \$TEST exit 0"
exit 0
EOF
chmod +x "$W/et/engine-test.sh"
env_run() {  # env_run OUTNAME ARGS...: record.sh with the stubs in place; output in $W/OUTNAME.txt
  local o=$1; shift
  env PATH="$W/bin:$PATH" FOLLOW_SETTLE=0.3 FAKE_LOG="$W/systemctl.log" FAKE_CALLS="$W/calls.log" P="$P" ET="$W/et/engine-test.sh" TESTDIR="$W/tests" TOKENS="$P/testdata/tokens.npy" \
    WORKERS="w1 w2 w3" WUSER=u HH=1111 OUT="$W/$o" bash "$TRACES/record.sh" "$@" > "$W/$o.txt" 2>&1
}

# ---- the script exists and parses
[ -x "$TRACES/record.sh" ]; ok $? "record.sh is there and executable"
bash -n "$TRACES/record.sh" 2> /dev/null; ok $? "record.sh parses"

# ---- two good recordings
: > "$W/calls.log"
env_run r1 "$W/BIN" cancel disk
rc=$?; ok $rc "two recordings (cancel, disk) end with exit 0 ($rc)"
for n in cancel disk; do
  [ -s "$W/r1/traces/$n.1.t1.gz" ]; ok $? "$n: rank 0's file is gzipped into traces/"
  [ "$(zcat "$W/r1/traces/$n.1.t1.gz" 2> /dev/null | grep -o ' base=[^ ]*' | tr -d '\n')" = " base=/store/rank0.tr1111${n}" ]; ok $? "$n: the base= path is neutral (/store/rank0.<tag>)"
  zcat "$W/r1/traces/$n.1.t1.gz" 2> /dev/null | sed -n 2p | grep -q '^geom rank=0 .* imager=1'; ok $? "$n: rank 0's header says imager=1"
  line=$(cd "$W/r1/traces" 2> /dev/null && grep " $n.1.t1.gz\$" RECORDED.sha256)
  [ -n "$line" ] && [ "$line" = "$(cd "$W/r1/traces" && sha256sum "$n.1.t1.gz")" ]; ok $? "$n: the sha256 line is the file's"
  [ ! -e "$P/spill/rank0.tr1111$n.spill" ] && [ ! -e "$P/spill/rank0.tr1111$n.index" ]; ok $? "$n: the temporary tag's files are removed after the recording"
done
[ -e "$P/spill/rank0.test.spill" ]; ok $? "the kept test cache's file is untouched"
has "^ET cancel_test.py \| --disk-gib 48 --disk-tag tr1111cancel --setenv DSGB10_STORE_TRACE=$W/r1/cancel/tr --setenv DSGB10_STORE_CHECK=1 \| maxctx= " "$W/calls.log"; ok $? "cancel: the serving settings, the tag, the trace directory and the check on every rank, the test"
has "^ET disk_test.py \| --slots 1 --big-slots 0 --snap-every 4096 --pool-tokens 240000 --disk-gib 32 --disk-tag tr1111disk .*\| maxctx=70000 \| " "$W/calls.log"; ok $? "disk: the compare arm on the test header's spilling server (1 line, MAXCTX 70000)"
bad=$(grep -oE -- '--disk-gib [0-9.]+' "$W/calls.log" | awk '$2 > 48' | wc -l)
[ "$bad" = 0 ]; ok $? "no start names a tier over 48 GiB"
n=$(grep -c '^ET ' "$W/calls.log"); c=$(grep -c '^COLD .* 1$' "$W/calls.log")
[ "$n" -gt 0 ] && [ "$n" = "$c" ]; ok $? "every start asks for a cold cache (COLD_CACHE=1: $c of $n)"
bad=$(grep -E '^ET ' "$W/calls.log" | grep -cE -- '--disk-tag (test|service)( |$)')
[ "$bad" = 0 ]; ok $? "no start names the kept test cache or the service tag"
grep -q '^systemctl --user stop pico-front pico-engine' "$W/systemctl.log"; ok $? "the engine is stopped before its files are gathered"
has 'HELD, NOTHING RESTORED' "$W/r1.txt"; ok $? "a clean run prints the held state and the hand commands, and puts nothing back"

# ---- a bad recording holds: the tag stays, the next one does not start, the state is printed
: > "$W/calls.log"
FAKE_FAIL_TAG=disk env_run r2 "$W/BIN" cancel disk lines
rc=$?; [ "$rc" = 1 ]; ok $? "a test that exits 1 stops the window with exit 1 ($rc)"
[ -e "$P/spill/rank0.tr1111disk.spill" ]; ok $? "the failed recording's tag is not removed"
[ ! -e "$P/spill/rank0.tr1111cancel.spill" ]; ok $? "the recording before it was removed as usual"
! grep -q 'lines_test' "$W/calls.log"; ok $? "the recording after the failure does not start"
has 'STOP: disk: the test exited 1' "$W/r2.txt" && has 'by hand, tag tr1111disk' "$W/r2.txt"; ok $? "the stop names the test and the hand command for the tag"
rm -f "$P"/spill/rank0.tr1111*

# ---- a FAIL line in an exit-0 run stops it too
FAKE_FAIL_LINE=1 env_run r3 "$W/BIN" snap
rc=$?; [ "$rc" = 1 ] && has 'STOP: snap: the output has a FAIL line' "$W/r3.txt"; ok $? "a FAIL line in the output stops the window even when the test exited 0 ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- a recording of an engine without the imager is refused
NO_IMAGER=1 env_run r4 "$W/BIN" cancel
rc=$?; [ "$rc" = 1 ] && has 'no imager=1' "$W/r4.txt"; ok $? "a header without imager=1 on a tier stops the window ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- the four ranks' files must be the same
FAKE_DIFF=1 env_run r4b "$W/BIN" cancel
rc=$?; [ "$rc" = 1 ] && has 'STOP: cancel: the four ranks. files are not the same' "$W/r4b.txt" && [ ! -e "$W/r4b/traces/cancel.1.t1.gz" ]; ok $? "a rank whose file differs stops the window and nothing is placed ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- the kept test cache is never a recording's tag
: > "$W/calls.log"
KEPT_TAG=tr1111cancel env_run r4c "$W/BIN" cancel
rc=$?; [ "$rc" = 1 ] && has 'is not a temporary tag' "$W/r4c.txt" && ! grep -q '^ET ' "$W/calls.log"; ok $? "a tag that is the kept cache's is refused before the engine starts ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- a tag that has files before its start is refused
: > "$W/calls.log"; touch "$P/spill/rank0.tr1111cancel.spill"
env_run r8 "$W/BIN" cancel; rc=$?
[ "$rc" = 1 ] && has 'tag tr1111cancel has files' "$W/r8.txt" && ! grep -q '^ET ' "$W/calls.log"; ok $? "a tag with files from an earlier run is refused before the engine starts ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- a recorded start that reused a file is refused
FAKE_REUSE=1 env_run r9 "$W/BIN" cancel; rc=$?
[ "$rc" = 1 ] && has 'reuse=1' "$W/r9.txt" && [ ! -e "$W/r9/traces/cancel.1.t1.gz" ] && [ -e "$P/spill/rank0.tr1111cancel.spill" ]; ok $? "a disk entry with reuse=1 stops the window, places nothing and keeps the tag ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- the tag is gone on all four Sparks after a good recording, or the window stops
FAKE_OTHER_DIR=1 env_run r10 "$W/BIN" cancel; rc=$?
[ "$rc" = 1 ] && has 'files of tag tr1111cancel are left' "$W/r10.txt" && has 'other-spill' "$W/r10.txt"; ok $? "a worker whose files the removal did not reach stops the window, naming them ($rc)"
rm -rf "$P"/spill/rank0.tr1111* "$HOME/other-spill"

# ---- serve: the plain run and the --ced run in one start, as the old recording had; the plain run does not gate
: > "$W/calls.log"
FAKE_PLAIN_FAILS=1 env_run r11 "$W/BIN" serve; rc=$?
ok $rc "serve records although the plain run prints FAIL lines (an engine that is not --exact: $rc)"
a=$(grep -n "^serve_test.py --socket $P/run/engine.sock --tokens $P/testdata/tokens.npy\$" "$W/calls.log" | cut -d: -f1)
b=$(grep -n "^serve_test.py --socket $P/run/engine.sock --tokens $P/testdata/tokens.npy --ced\$" "$W/calls.log" | cut -d: -f1)
[ -n "$a" ] && [ -n "$b" ] && [ "$a" -lt "$b" ]; ok $? "serve: the plain run, then the --ced run, against one start"
has '^ET serve.py \| --disk-gib 48 ' "$W/calls.log"; ok $? "serve: one start on the serving settings"
FAKE_CED_FAILS=1 env_run r12 "$W/BIN" serve; rc=$?
[ "$rc" = 1 ] && has 'STOP: serve: the output has a FAIL line|STOP: serve: serve_test.py exited 1' "$W/r12.txt"; ok $? "a failing --ced run stops the window ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- disk on the old W2 start when asked
: > "$W/calls.log"
DISK_SHAPE=w2 env_run r13 "$W/BIN" disk; rc=$?
[ "$rc" = 0 ] && has "^ET disk_test.py \| --slots 4 --big-slots 0 --pool-tokens 110000 --disk-gib 32 .*\| maxctx=110000 \| .* --arm tight\$" "$W/calls.log"; ok $? "DISK_SHAPE=w2 records the old start with the tight arm ($rc)"
rm -f "$P"/spill/rank0.tr1111*

# ---- inputs checked before the first start
: > "$W/calls.log"
FILL_PY=$W/none.py env_run r14 "$W/BIN" cancel churn_images; rc=$?
[ "$rc" = 1 ] && has 'FILL_PY' "$W/r14.txt" && ! grep -q '^ET ' "$W/calls.log"; ok $? "a churn recording's missing client stops the window before any start ($rc)"
cp "$P/bin/pico-ctl.sh" "$W/pico-ctl.keep"; printf '#!/bin/bash\nexit 2\n' > "$P/bin/pico-ctl.sh"
env_run r15 "$W/BIN" cancel; rc=$?
cp "$W/pico-ctl.keep" "$P/bin/pico-ctl.sh"
[ "$rc" = 1 ] && has 'pico-ctl.sh' "$W/r15.txt" && ! grep -q '^ET ' "$W/calls.log"; ok $? "an installed pico-ctl.sh without tag-files stops the window before any start ($rc)"

# ---- names
env_run r5 "$W/BIN" kept_test; rc=$?
[ "$rc" = 2 ] && has 'kept_test is not scripted' "$W/r5.txt"; ok $? "kept_test is refused as not scripted (exit $rc)"
env_run r6 "$W/BIN" nosuch; rc=$?
[ "$rc" = 2 ] && has 'unknown trace nosuch' "$W/r6.txt"; ok $? "an unknown name is refused (exit $rc)"
[ ! -e "$W/r6/cancel" ]; ok $? "nothing is started for a refused name"

# ---- the variants and the multi-test start
: > "$W/calls.log"; : > "$W/calls.log.pids"
env_run r7 "$W/BIN" lazy_window lazy_window_idle engram_lend image_link_pass disk_full lines
rc=$?; ok $rc "lazy_window, lazy_window_idle, engram_lend, image_link_pass, disk_full and lines record ($rc)"
has "^ET lazy_window_test.py \| --slots 4 --big-slots 0 --pool-free-gib 10 --disk-gib 48 --window-idle-s 0 --setenv DSGB10_LOG_DETAIL=1 .*\| maxctx=4194304 \| .* --only a,b,c\$" "$W/calls.log"; ok $? "lazy_window: the engine's idle close off, checks a b c"
has "^ET lazy_window_test.py \| .*--window-idle-s 60 --setenv DSGB10_LOG_DETAIL=1 .*--only a,b,c,d,e --idle-s 60\$" "$W/calls.log"; ok $? "lazy_window_idle: the engine's idle close at 60 s, checks a to e, the test's idle wait 60 s"
has "^ET engram_lend.py \| --disk-gib 48 .*\| maxctx=4194304 " "$W/calls.log" && has "^engram_lend_test.py resize --socket $P/run/engine.sock --hosts local u@w1 u@w2 u@w3 --sizes 2048,6912,4096 --log $W/r7/engram_lend/rank0.log\$" "$W/calls.log" \
  && has "^JOURNALCTL --user -u pico-engine.service -f -o cat --since now\$" "$W/calls.log" \
  && has "^engram_lend_test.py identity --socket $P/run/engine.sock --tokens $P/testdata/tokens.npy --out-dir $W/r7/engram_lend/identity\$" "$W/calls.log"; ok $? "engram_lend: one start, then resize and identity against it"
has "^ET image_link_test.py \| --slots 2 --big-slots 0 --pool-tokens 250000 --disk-gib 1 .*\| maxctx=200000 " "$W/calls.log"; ok $? "image_link_pass: the test's header settings, a 1 GiB tier"
has "^ET disk_full_test.py \| --slots 2 --big-slots 0 --snap-every 4096 --pool-tokens 250000 --disk-gib 1 .*\| maxctx=100000 \| .*--conversations 80\$" "$W/calls.log"; ok $? "disk_full: 80 conversations on a 1 GiB tier"
has "^ET lines_test.py \| --slots 32 --disk-gib 48 " "$W/calls.log"; ok $? "lines: 32 lines"
n=$(find "$W/r7/traces" -name '*.t1.gz' | wc -l)
[ "$n" = 6 ] && [ "$(wc -l < "$W/r7/traces/RECORDED.sha256")" = 6 ]; ok $? "six traces and six sha256 lines ($n)"
[ "$(ls "$P/spill")" = "rank0.test.spill" ]; ok $? "after six recordings only the kept test cache's file is left"
rm -f "$P"/spill/rank0.tr1111*

# ---- engram_lend's journal follower: gone after a good recording; a dead one stops the window before resize; gone after a stop
follower_alive() { local p; for p in $(cat "$W/calls.log.pids" 2> /dev/null); do kill -0 "$p" 2> /dev/null && return 0; done; return 1; }
[ -s "$W/calls.log.pids" ] && ! follower_alive; ok $? "the good engram_lend recording started a follower and left none running"
: > "$W/calls.log"; : > "$W/calls.log.pids"
FAKE_JOURNAL_DEAD=1 env_run r16 "$W/BIN" engram_lend; rc=$?
[ "$rc" = 1 ] && has 'journal follower .* is not running' "$W/r16.txt" && ! has '^engram_lend_test.py resize' "$W/calls.log"; ok $? "a journal follower that died at once stops the window before resize runs ($rc)"
rm -f "$P"/spill/rank0.tr1111*  # the held window kept its tag
: > "$W/calls.log"; : > "$W/calls.log.pids"
FAKE_TEST_EXIT=1 env_run r17 "$W/BIN" engram_lend; rc=$?
[ "$rc" = 1 ] && has '^engram_lend_test.py resize .* --log ' "$W/calls.log" && ! has '^engram_lend_test.py identity' "$W/calls.log"; ok $? "a resize that fails stops the window ($rc)"
[ -s "$W/calls.log.pids" ] && ! follower_alive; ok $? "the stopped window left no follower running"
rm -f "$P"/spill/rank0.tr1111*

# ---- finish: on a copy of the traces folder (never the tree's own)
T2=$W/tree/engine/model/tests/traces
mkdir -p "$T2"
cp "$TRACES/record.sh" "$TRACES/MANIFEST" "$T2/"
for n in cancel disk; do cp "$TRACES/$n.1.t1.gz" "$T2/"; done
cat > "$W/sct" <<EOF
#!/bin/bash
# stands for store_core_test built from $T2 (the traces folder is compiled in)
case \$1 in
  --rewrite) [ -z "\${SCT_REFUSE:-}" ] || { echo "not followed"; exit 1; }; cp "\$2" "\$3" ;;
  --blind) zcat "\$2" | sed -E 's/^(D [0-9]+ .*)\$/\1 o=00/' | gzip -9 -n > "\$3" ;;
  *) echo "store_core_test: all checks passed"; exit 0 ;;
esac
EOF
chmod +x "$W/sct"
before=$(grep -c . "$T2/MANIFEST")
bash "$T2/record.sh" finish "$W/sct" "$W/r1" cancel > "$W/f1.txt" 2>&1; rc=$?
ok $rc "finish with a core that follows the recording ends with exit 0 ($rc)"
[ "$(zcat "$T2/cancel.1.t1.gz" | grep -c '^D .* o=00$')" -gt 0 ]; ok $? "finish placed the rewritten file with the layout-free digest over the old one"
want=$(sha256sum "$T2/cancel.1.t1.gz" | cut -d' ' -f1)
[ "$(grep -c " cancel.1.t1.gz\$" "$T2/MANIFEST")" = 1 ] && grep -q "^$want  cancel.1.t1.gz\$" "$T2/MANIFEST" && [ "$(grep -c . "$T2/MANIFEST")" = "$before" ] \
  && ! cmp -s "$T2/cancel.1.t1.gz" "$TRACES/cancel.1.t1.gz" && ! cmp -s "$T2/MANIFEST" "$TRACES/MANIFEST"; ok $? "finish replaced cancel's MANIFEST line (the new file's sha256) and no other"
cmp -s "$T2/disk.1.t1.gz" "$TRACES/disk.1.t1.gz"; ok $? "a trace it was not given is untouched"
cmp -s "$W/r1/finish/undo/cancel.1.t1.gz" "$TRACES/cancel.1.t1.gz" && cmp -s "$W/r1/finish/undo/MANIFEST" "$TRACES/MANIFEST" && has 'undo' "$W/f1.txt"; ok $? "finish keeps the files it replaced and says where"
bash "$T2/record.sh" finish "$W/sct" "$W/r1" cancel > "$W/f1b.txt" 2>&1; rc=$?
[ "$rc" = 0 ] && cmp -s "$W/r1/finish/undo/cancel.1.t1.gz" "$TRACES/cancel.1.t1.gz" && cmp -s "$W/r1/finish/undo/MANIFEST" "$TRACES/MANIFEST"; ok $? "a second finish on one folder keeps the first's originals in undo ($rc)"
cp "$TRACES/MANIFEST" "$T2/MANIFEST"; cp "$TRACES/cancel.1.t1.gz" "$T2/"
SCT_REFUSE=1 bash "$T2/record.sh" finish "$W/sct" "$W/r1" cancel > "$W/f2.txt" 2>&1; rc=$?
[ "$rc" = 1 ] && cmp -s "$T2/cancel.1.t1.gz" "$TRACES/cancel.1.t1.gz" && cmp -s "$T2/MANIFEST" "$TRACES/MANIFEST"; ok $? "a recording the core does not follow is not placed and the MANIFEST stays ($rc)"
printf '#!/bin/bash\nexit 0\n' > "$W/sct2"; chmod +x "$W/sct2"
bash "$T2/record.sh" finish "$W/sct2" "$W/r1" cancel > "$W/f3.txt" 2>&1; rc=$?
[ "$rc" = 2 ] && has 'not built from this tree' "$W/f3.txt"; ok $? "a store_core_test built from another tree is refused ($rc)"

TREE_CHECK=0 bash "$T2/record.sh" finish "$W/sct2" "$W/r1" cancel > "$W/f4.txt" 2>&1; rc=$?
[ "$rc" = 1 ] && ! has 'not built from this tree' "$W/f4.txt" && has 'the core does not follow|has no o=' "$W/f4.txt"; ok $? "TREE_CHECK=0 skips the check of the tree the core was built from, and a core that writes nothing places nothing ($rc)"

echo "$checks checks, $fails failed"
[ "$fails" = 0 ]
