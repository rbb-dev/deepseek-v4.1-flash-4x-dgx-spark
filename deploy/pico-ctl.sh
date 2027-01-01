#!/usr/bin/env bash
# The helper the systemd units call (deploy/README.md). pico-engine.service runs rank 0 in the foreground as its main
# process; this script is its ExecStartPre (prepare: the GPU clock, the workers' files, the page cache, the memory check,
# ranks 1-3), its ExecStartPost (ready: waits for the engine's socket) and its ExecStopPost (reap: what is left of ranks
# 1-3). install puts the built binaries and the units in place and enables and starts nothing. cache prints, for every Spark, the SSD cache
# file of each tag in its spill directory (prepare prints it too, before the ranks start): the serving tag's and every other tag's, which
# take the space the serving tag's offer is made from, and what the next serving start will do with the kept file (hold it, cut it to the offer,
# grow it back, or leave it under a disk too short for a tier). drop-tag TAG removes a finished temporary tag's files on all four Sparks (never
# the tag the installed settings serve from, never a tag an engine runs on any Spark).
#
# tag-files TAG says whether a tag has files on any Spark (exit 0: none anywhere, 1: some, 2: a Spark was not read): a cold-cache run needs a tag nothing has written.
#
#   pico-ctl.sh prepare | ready | reap | install SRC_TREE | status | cache | drop-tag TAG | tag-files TAG
#
# Settings: ~/dsgb10/pico.env (pico.env.example). Every file lives under ~/dsgb10 on every Spark. SSH_WAIT_S (default 600): how long
# prepare waits, for all workers together, for them to answer ssh (at boot they may still be starting); then the start stops.
set -euo pipefail
PICO=${PICO:-$HOME/dsgb10}
BIN=$PICO/bin RUN=$PICO/run LOGS=$PICO/logs
# pico.env in systemd's EnvironmentFile syntax (KEY=value, unquoted, spaces kept): read as systemd reads it, never sourced
if [ -r "$PICO/pico.env" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
    if [[ $line =~ ^([A-Z_][A-Z0-9_]*)=(.*)$ ]]; then export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"; fi
  done < "$PICO/pico.env"
fi
export FLEET=$BIN/fleet.conf
NAME=dsgb10_rank
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=10)
log() { echo "pico-ctl: $*"; }
die() { echo "pico-ctl: $*" >&2; exit 1; }

load_fleet() {
  # shellcheck source=/dev/null
  . "$BIN/fleet.sh"
  fleet_load "$FLEET" || die "the fleet file $FLEET"
}

# the engine's arguments, the same on every rank (rank 0's ExecStart passes these and --rank 0)
engine_args() { echo "--mode serve --socket $RUN/engine.sock --disk-tag service ${ENGINE_ARGS:-}"; }

# shell text for a box: wait up to $1 s for its ranks to exit, then pkill -x, 10 s more, then -9 (the process name exactly)
reap_text() {
  echo "for i in \$(seq $((2 * $1))); do pgrep -x $NAME > /dev/null || exit 0; sleep 0.5; done; pkill -x $NAME; for i in \$(seq 20); do pgrep -x $NAME > /dev/null || exit 0; sleep 0.5; done; pkill -9 -x $NAME"
}

# ---- the SSD cache files in each Spark's spill directory: rank<r>.<tag>.spill (and .index) for the serving tag (`service`, or the last --disk-tag of
# the serving settings) and for every other tag a test or an arm used. The serving start offers each Spark's free space minus 32 GiB with its own file counted as free, and never less than that file, so the other
# tags' files can keep it from growing but take nothing from it (docs/engine.md, "Start-up").

# rank $1's spill directory as the fleet file writes it ({rank} replaced; a leading ~/ is that Spark's home, which its own shell expands)
spill_dir() {
  local d= def='~/dsgb10/spill'
  if declare -F fleet_get > /dev/null; then
    d=$(fleet_get "RANK${1}_SPILL")
    [ -z "$d" ] || d=$(fleet_rank "$d" "$1")
  fi
  echo "${d:-$def}"
}
# a path as this Spark's own shell reads it: ~/ is $HOME
home_path() { case $1 in "~/"*) echo "$HOME/${1#\~/}" ;; *) echo "$1" ;; esac; }

# shell text for a box: "TAG BYTES" for every cache file in directory $1 (as that box's shell reads it; "-" is an untagged file), "@free BYTES" for the
# directory's free space, "@want BYTES" for the size the serving tag's ($2) file is to grow back to (recorded beside it by a start that cut it for want of room),
# "@size BYTES" for the size chosen on the dashboard (recorded beside it too; it takes the place of --disk-gib)
# and "@head FORMAT RESULTS SET" for that file's cache format, model results number and file set, from the first good copy of its header ("@head none": no copy
# has the header's mark; model/file_header.h: words 0, 4, 5 and 12 of the copies at 0 and at 384 KiB). SET holds the image encoder's number too: the four files must agree on it
cache_text() {
  local d=$1 tag=${2:-service}
  cat <<EOF
cd $d 2>/dev/null || exit 0
for f in rank?.*.spill; do [ -f "\$f" ] || continue; t=\${f#rank?.}; echo "\${t%.spill} \$(stat -c %s "\$f")"; done
for f in rank?.spill; do [ -f "\$f" ] && echo "- \$(stat -c %s "\$f")"; done
echo "@free \$(df -P -B1 . 2>/dev/null | awk 'NR == 2 { print \$4 }')"
for f in rank?.$tag.want; do [ -f "\$f" ] && echo "@want \$(head -c 40 "\$f" | tr -d '\n')"; done
for f in rank?.$tag.size; do [ -f "\$f" ] && echo "@size \$(head -c 40 "\$f" | tr -d '\n')"; done
for f in rank?.$tag.spill; do
  [ -f "\$f" ] || continue
  h=
  for at in 0 393216; do
    [ -n "\$h" ] || h=\$(od -An -v -tx8 -w8 -j \$at -N 104 "\$f" 2>/dev/null | awk '{ w[NR] = \$1 } END { if (w[1] == "3130484647514344") print "0x" substr(w[5], 9), "0x" substr(w[5], 1, 8), w[13] "-" w[6] }')
  done
  if [ -n "\$h" ]; then set -- \$h; echo "@head \$(printf '%d %d' "\$1" "\$2") \$3"; else echo "@head none"; fi
done
exit 0
EOF
}

# one Spark's lines from its "TAG BYTES" lines on stdin: the line to show, then "@S\tlabel\tfile\toffer\twant\tbyroom\thead" for the summary. The serving start's offer is the
# free space plus its own file (the engine counts it as free), less 32 GiB but never less than that file, at most the size chosen on the dashboard, else --disk-gib ($2, in GiB); $3 is the serving tag; byroom: the offer is the room, not --disk-gib
cache_line() {
  sort | awk -v label="$1" -v cap="$2" -v tag="${3:-service}" '
    function gib(b) { return sprintf("%.2f GiB", b / 1073741824) }
    NF < 2 { next }
    $1 == "@free" { free = $2 + 0; hasfree = 1; next }
    $1 == "@want" { want = ($2 ~ /^[0-9]+$/) ? $2 + 0 : 0; next }
    $1 == "@size" { chosen = ($2 ~ /^[0-9]+$/) ? $2 + 0 : 0; next }
    $1 == "@head" { head = $2 == "none" ? "none" : $2 " " $3 " " $4; next }
    $1 == tag { sv = $2 + 0; have = 1; next }
    { oth += $2; list = list (list == "" ? "" : ", ") ($1 == "-" ? "(untagged)" : $1) " " gib($2); n++ }
    END {
      room = free + sv - 34359738368; if (room < sv) room = sv
      offer = chosen ? chosen : cap * 1073741824; byroom = 0; if (chosen > sv && chosen > want) want = chosen
      if (room < offer) { offer = room; byroom = 1 }
      printf "pico-ctl: cache files on %s: %s %s (the serving tag)", label, tag, have ? gib(sv) : "none"
      if (n) printf "; other tags %s: %s", gib(oth), list
      else printf "; no other tag\047s files"
      if (chosen) printf "; size chosen on the dashboard %s", gib(chosen)
      if (hasfree) printf "; free %s, offer %s\n", gib(free), gib(offer)
      else printf "\n"
      printf "@S\t%s\t%d\t%d\t%d\t%d\t%s\n", label, have ? sv : -1, hasfree ? offer : -1, want, byroom, head == "" ? "none" : head
    }'
}

# what the next serving start will do with the kept files, from every Spark's "@S" line on stdin (the rule of model/start_rule.h); the serving size
# is the installed settings' --disk-gib (the served default, 512, when they give none). $1: the "FORMAT RESULTS" the serving engine reads ("": it does not say,
# and the files' are not compared with it)
cache_verdict() {
  awk -F'\t' -v eng="$1" '
    function gib(b) { return sprintf("%.2f GiB", b / 1073741824) }
    $1 != "@S" { next }
    { n++; lab[n] = $2; f[n] = $3 + 0; o[n] = $4 + 0; w[n] = $5 + 0; br[n] = $6 + 0; h[n] = $7 }
    END {
      if (!n) exit
      for (i = 1; i <= n; i++) { if (f[i] < 0) nofile = nofile (nofile == "" ? "" : ", ") lab[i]; if (o[i] < 0) { unk = 1 } }
      if (unk) { print "pico-ctl: the next serving start: the free space of a Spark was not read"; exit }
      if (nofile != "") { print "pico-ctl: the next serving start makes new cache files on every Spark: there is no kept file on " nofile; exit }
      split(eng, e2, " ")
      for (i = 1; i <= n && bad == ""; i++) {
        split(h[i], x, " ")
        if (h[i] == "none") bad = "the kept file on " lab[i] " has no header an engine reads"
        else if (eng != "" && x[1] != e2[1]) bad = "the kept file on " lab[i] " has cache format " x[1] ", the engine reads " e2[1]
        else if (eng != "" && x[2] != e2[2]) bad = "the kept file on " lab[i] " has model results " x[2] ", the engine reads " e2[2]
        else if (h[i] != h[1]) bad = "the kept files on " lab[1] " and " lab[i] " are not of one set"
      }
      if (bad != "") { print "pico-ctl: the next serving start makes new cache files on every Spark: " bad; exit }
      sm = lg = f[1]; mo = o[1]; who = lab[1]; wl = (w[1] > f[1] ? w[1] : f[1])
      for (i = 2; i <= n; i++) {
        if (f[i] < sm) sm = f[i]; if (f[i] > lg) lg = f[i]
        if (o[i] < mo) { mo = o[i]; who = lab[i] }
        e = (w[i] > f[i] ? w[i] : f[i]); if (e < wl) wl = e
      }
      if (mo < 1073741824) {
        printf "pico-ctl: the next serving start has no tier (the smallest offer, %s on %s, is under 1 GiB): the kept files are left as they are for the next start\n", gib(mo), who
      } else if (mo < sm || lg > sm) {
        t = (mo < sm ? mo : sm)
        printf "pico-ctl: the next serving start will cut the tier from %s to %s (%s): the conversations with a piece past the cut are dropped, the others stay\n", gib(lg), gib(t),
               (mo < sm ? "the smallest offer, on " who : "the smallest file")
      } else if (wl > sm) {
        g = (wl < mo ? wl : mo)
        for (i = 1; i <= n; i++) if (o[i] == mo && br[i]) room = 1
        if (g <= sm + 1048576 && !room) printf "pico-ctl: the next serving start holds every Spark\047s kept file (%s; the smallest offer, %s on %s): --disk-gib is the size now, so the record of the larger size it grows back to is dropped\n", gib(sm), gib(mo), who
        else if (g > sm + 1048576) printf "pico-ctl: the next serving start will grow back the tier from %s to %s (the size chosen, or the one it had before a cut for want of room, as far as the smallest offer, %s on %s, goes)\n", gib(sm), gib(g), gib(mo), who
        else printf "pico-ctl: the next serving start holds every Spark\047s kept file (%s; the smallest offer, %s on %s)\n", gib(sm), gib(mo), who
      } else {
        printf "pico-ctl: the next serving start holds every Spark\047s kept file (%s; the smallest offer, %s on %s)\n", gib(sm), gib(mo), who
      }
    }'
}

# the ENGINE_ARGS of the serving settings: pico.env.serving while a test holds the installed ones (engine-test.sh keeps the serving copy), else the installed pico.env
serving_args() {
  local f=$PICO/pico.env
  [ ! -r "$PICO/pico.env.serving" ] || f=$PICO/pico.env.serving
  grep -m1 '^ENGINE_ARGS=' "$f" 2> /dev/null | cut -d= -f2- || true
}

# the tag the serving start's cache files carry: the last --disk-tag of the serving settings, as the engine takes it, else `service`
serving_tag() {
  local t
  t=$(grep -oE -- '--disk-tag [a-z0-9_-]+' <<< "$(serving_args)" | tail -1 | cut -d' ' -f2 || true)
  echo "${t:-service}"
}

# the cache format and the model results number the serving engine reads ("1 1"), asked of its binary: bin/dsgb10_rank.serving while a test holds the
# installed one; nothing when it does not know the question
engine_cache_versions() {
  local b=$BIN/$NAME v
  [ ! -x "$BIN/$NAME.serving" ] || b=$BIN/$NAME.serving
  v=$(timeout 10 "$b" --cache-versions 2> /dev/null) || return 0
  [[ ! $v =~ ^[0-9]+\ [0-9]+$ ]] || echo "$v"
}

# the cache files of every tag on every box, and what the serving start will do with its own: a note, never a refusal (a Spark that does not answer is said so)
cache_note() {
  local w out r=1 others=0 line res summary cap tag eng
  tag=$(serving_tag)
  cap=$(grep -oE -- '--disk-gib [0-9.]+' <<< "$(serving_args)" | tail -1 | cut -d' ' -f2 || true)
  cap=${cap:-512}  # the served default (engine/server/served.h)
  out=$(bash -c "$(cache_text "$(home_path "$(spill_dir 0)")" "$tag")" 2> /dev/null) || out=
  res=$(printf '%s\n' "$out" | cache_line "rank 0" "$cap" "$tag") || res="pico-ctl: cache files on rank 0: not read"
  line=$(head -n 1 <<< "$res")
  summary=$(grep '^@S' <<< "$res" || true)
  echo "$line"
  case $line in *"; other tags "*) others=1 ;; esac
  for w in "${FLEET_WORKERS[@]}"; do
    if out=$("${SSH[@]}" "$w" "$(cache_text "$(spill_dir "$r")" "$tag")" 2> /dev/null); then
      res=$(printf '%s\n' "$out" | cache_line "$w" "$cap" "$tag") || res="pico-ctl: cache files on $w: not read"
    else
      res="pico-ctl: cache files on $w: not read (ssh failed)"
    fi
    echo "$(head -n 1 <<< "$res")"
    case $res in *"; other tags "*) others=1 ;; esac
    summary="$summary${summary:+$'\n'}$(grep '^@S' <<< "$res" || true)"
    r=$((r + 1))
  done
  if [ "$(grep -c '^@S' <<< "$summary" || true)" = "$((${#FLEET_WORKERS[@]} + 1))" ]; then
    eng=$(engine_cache_versions)
    echo "$(printf '%s\n' "$summary" | cache_verdict "$eng")"  # printed by this shell: the journal can lose the unit of a line whose program has ended
    [ -n "$eng" ] || log "the engine does not say which cache version it reads: not compared with the kept files' (a start that cannot read them makes new ones)"
  else
    echo "pico-ctl: the next serving start: not every Spark's cache files were read, so what it will do with them is not said"
  fi
  [ "$others" = 0 ] || log "note: the other tags' files take space the serving tag's cache could grow into; pico-ctl.sh drop-tag TAG removes a finished tag's files"
  return 0
}

# shell text for a box: the --disk-tag of the engine running on it ("" when none runs): the last one on its command line, as the engine takes it
running_tag_text() {
  cat <<EOF
p=\$(pgrep -x $NAME 2> /dev/null | head -1)
[ -n "\$p" ] && [ -r "/proc/\$p/cmdline" ] && tr '\0' '\n' < "/proc/\$p/cmdline" | awk '\$0 == "--disk-tag" { getline; t = \$0 } END { print t }'
exit 0
EOF
}

# shell text for a box: the cache files of tag $2 in directory $1 removed (its files only: rank<r>.TAG.spill, .index, .index.new, .want (the size to grow
# back to), .size (the size chosen), the server's index and the ids folder), then "N files, M MiB"
drop_text() {
  local d=$1 t=$2
  cat <<EOF
cd $d 2>/dev/null || { echo "no spill directory"; exit 0; }
n=0; b=0
for f in rank?.$t.spill rank?.$t.index rank?.$t.index.new rank?.$t.want rank?.$t.want.new rank?.$t.size rank?.$t.size.new server.$t.index server.$t.index.new; do
  [ -f "\$f" ] || continue
  b=\$((b + \$(stat -c %s "\$f"))); n=\$((n + 1)); rm -f -- "\$f"
done
if [ -d ids.$t ]; then rm -rf -- ids.$t; n=\$((n + 1)); fi
echo "\$n files, \$((b >> 20)) MiB"
EOF
}

# shell text for a box: the names of the cache files of tag $2 in directory $1 (none: nothing printed)
tagfiles_text() {
  local d=$1 t=$2
  cat <<EOF
cd $d 2>/dev/null || exit 0
ls -1 -d rank?.$t.spill rank?.$t.index rank?.$t.index.new rank?.$t.want rank?.$t.want.new rank?.$t.size rank?.$t.size.new server.$t.index server.$t.index.new ids.$t 2> /dev/null
exit 0
EOF
}

# whether tag $1 has files on any Spark (a cold-cache test needs a tag nothing has written): 0 none anywhere, 1 some (named, per Spark), 2 a Spark was not read
tag_files() {
  local t=${1:-} w out r=1 found=0 unread=0
  [[ $t =~ ^[a-z0-9_-]{1,32}$ ]] || die "tag-files TAG: a tag is 1 to 32 of a-z, 0-9, _ and -"
  load_fleet
  out=$(bash -c "$(tagfiles_text "$(home_path "$(spill_dir 0)")" "$t")" 2> /dev/null) || out=
  if [ -n "$out" ]; then echo "pico-ctl: tag $t: files on rank 0: $(tr '\n' ' ' <<< "$out")"; found=1; fi
  for w in "${FLEET_WORKERS[@]}"; do
    if out=$("${SSH[@]}" "$w" "$(tagfiles_text "$(spill_dir "$r")" "$t")" 2> /dev/null); then
      if [ -n "$out" ]; then echo "pico-ctl: tag $t: files on $w: $(tr '\n' ' ' <<< "$out")"; found=1; fi
    else
      echo "pico-ctl: tag $t: $w was not read (ssh failed)"; unread=1
    fi
    r=$((r + 1))
  done
  [ "$unread" = 0 ] || return 2
  [ "$found" = 0 ] || return 1
  return 0
}

# a temporary tag's files removed on all four Sparks (a cold-cache test's: engine-test.sh prints this command): never the tag the installed settings
# serve from (the serving tag, whatever it is called), never a tag an engine holds open on any Spark
drop_tag() {
  local t=${1:-} w out r=1 failed=0 inst
  [[ $t =~ ^[a-z0-9_-]{1,32}$ ]] || die "drop-tag TAG: a tag is 1 to 32 of a-z, 0-9, _ and -; nothing was removed"
  [ "$t" != service ] || die "drop-tag: service is the serving tag, whose files are the users' kept conversations; nothing was removed"
  inst=$(grep -oE -- '--disk-tag [a-z0-9_-]+' <<< "${ENGINE_ARGS:-}" | tail -1 | cut -d' ' -f2 || true)
  [ "$inst" != "$t" ] || die "drop-tag: the installed settings (pico.env) name the tag $t: it is the tag the next start serves from; put the serving settings back first; nothing was removed"
  inst=$(grep -oE -- '--disk-tag [a-z0-9_-]+' <<< "$(grep -m1 '^ENGINE_ARGS=' "$PICO/pico.env.serving" 2> /dev/null || true)" | tail -1 | cut -d' ' -f2 || true)
  [ "$inst" != "$t" ] || die "drop-tag: the serving copy of the settings (pico.env.serving) names the tag $t: it is the serving tag; nothing was removed"
  load_fleet
  # a Spark that cannot be asked is not a Spark without an engine: nothing is removed anywhere
  out=$(bash -c "$(running_tag_text)" 2> /dev/null) || die "drop-tag: what runs on rank 0 could not be read; nothing was removed"
  [ "$out" != "$t" ] || die "drop-tag: the running engine on rank 0 uses the tag $t: its files go after it is stopped (systemctl --user stop pico-engine), never under it; nothing was removed"
  for w in "${FLEET_WORKERS[@]}"; do
    out=$("${SSH[@]}" "$w" "$(running_tag_text)" 2> /dev/null) || die "drop-tag: $w did not answer, so an engine may be using the tag $t there; nothing was removed"
    [ "$out" != "$t" ] || die "drop-tag: the running engine on $w uses the tag $t: its files go after it is stopped, never under it; nothing was removed"
  done
  if out=$(bash -c "$(drop_text "$(home_path "$(spill_dir 0)")" "$t")"); then log "tag $t: removed on rank 0: $out"; else echo "pico-ctl: tag $t: rank 0's files could not be removed" >&2; failed=1; fi
  for w in "${FLEET_WORKERS[@]}"; do
    if out=$("${SSH[@]}" "$w" "$(drop_text "$(spill_dir "$r")" "$t")"); then log "tag $t: removed on $w: $out"; else echo "pico-ctl: tag $t: $w did not answer: its files are NOT removed" >&2; failed=1; fi
    r=$((r + 1))
  done
  [ "$failed" = 0 ] || exit 1
}

# The kernel's background compaction is off while the engine runs (docs/operations.md).
compaction_text() {  # off|back, the run folder
  cat <<EOF
v=/proc/sys/vm/compaction_proactiveness; k=$2/compaction.was; b=\$(cat /proc/sys/kernel/random/boot_id); [ -r "\$v" ] || exit 0; n=\$(cat "\$v")
if [ $1 = off ]; then
  [ "\$n" != 0 ] || exit 0
  echo "\$n \$b" > "\$k" || exit 1
  sudo -n sysctl -qw vm.compaction_proactiveness=0 || { rm -f "\$k"; exit 1; }
elif [ -s "\$k" ]; then
  read -r was boot < "\$k"
  if [ "\$boot" = "\$b" ] && [ "\$n" = 0 ]; then sudo -n sysctl -qw "vm.compaction_proactiveness=\$was" || exit 1; fi
  rm -f "\$k"
fi
EOF
}
kernel_compaction() {  # off|back
  local w
  bash -c "$(compaction_text "$1" "$RUN")" || log "the kernel's background compaction: $1 was refused here (going on)"
  for w in "${FLEET_WORKERS[@]}"; do
    timeout 20 "${SSH[@]}" "$w" "$(compaction_text "$1" dsgb10/run)" || log "the kernel's background compaction: $1 was refused on $w (going on)"
  done
}

prepare() {
  load_fleet
  local w r a f low=
  # at boot the workers may still be starting: wait for them to answer ssh, up to SSH_WAIT_S seconds (10 minutes) for all of
  # them together, so that the first start does not fail and back off; a worker still silent then stops the start
  local deadline=$((SECONDS + ${SSH_WAIT_S:-600})) left
  for w in "${FLEET_WORKERS[@]}"; do
    until "${SSH[@]}" "$w" true 2> /dev/null; do
      left=$((deadline - SECONDS))
      (( left > 0 )) || die "$w did not answer ssh within ${SSH_WAIT_S:-600} s"
      sleep $(( left < 10 ? left : 10 ))
    done
  done
  mkdir -p "$RUN" "$LOGS"
  # the GPU clock limit on all four Sparks (GPU_CLOCK, MHz; never unlocked). GPU_CLOCK_TOOL, if set, is run as
  # "TOOL LIMIT [ssh targets...]" (the contract of DGX_FAN_CLOCK_TOOL); otherwise each Spark gets nvidia-smi's lock.
  if [ -n "${GPU_CLOCK_TOOL:-}" ]; then
    "$GPU_CLOCK_TOOL" "${GPU_CLOCK:-2200}" "${FLEET_WORKERS[@]}" || die "the GPU clock (${GPU_CLOCK:-2200}) was not set on every Spark"
  else
    sudo -n nvidia-smi -lgc "0,${GPU_CLOCK:-2200}" > /dev/null || die "the GPU clock was not set on this Spark"
    for w in "${FLEET_WORKERS[@]}"; do
      "${SSH[@]}" "$w" "sudo -n nvidia-smi -lgc 0,${GPU_CLOCK:-2200}" > /dev/null || die "the GPU clock was not set on $w"
    done
  fi
  # the engine binary, the fleet file, the confidence network's weights and the abliteration files (~/dsgb10/ablit) on the workers, at the paths
  # rank 0 has them (small files; every rank reads them). The rank files, Engram shards, vision files and the copy table
  # are NOT copied here: docs/setup.md puts them on every Spark before the first start
  for w in "${FLEET_WORKERS[@]}"; do
    "${SSH[@]}" "$w" "mkdir -p dsgb10/bin dsgb10/logs dsgb10/run"
    scp -q -o BatchMode=yes -o ConnectTimeout=10 "$BIN/cfmlp_cml.bin" "$w:dsgb10/bin/cfmlp_cml.bin"
    "${SSH[@]}" "$w" "mkdir -p dsgb10/ablit"
    for f in "$PICO"/ablit/*.bin; do
      [ ! -r "$f" ] || scp -q -o BatchMode=yes -o ConnectTimeout=10 "$f" "$w:dsgb10/ablit/$(basename "$f")"
    done
    scp -q -o BatchMode=yes -o ConnectTimeout=10 "$BIN/$NAME" "$w:dsgb10/bin/$NAME.new"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$w" "cat > dsgb10/bin/fleet.conf.new && mv -f dsgb10/bin/$NAME.new dsgb10/bin/$NAME && mv -f dsgb10/bin/fleet.conf.new dsgb10/bin/fleet.conf" < "$BIN/fleet.conf"
  done
  # strays out on every box
  bash -c "$(reap_text 0)"
  for w in "${FLEET_WORKERS[@]}"; do "${SSH[@]}" "$w" "$(reap_text 0)"; done
  # the page cache of every model file on every box dropped (every rank's weights and Engram shards under ~/dsgb10,
  # rank 0 holds them all after a conversion, and the checkpoint's shards): on GB10 a CUDA allocation sees only free
  # pages, and the session store is sized by the rank with the least
  local files="'$PICO/weights/*.dsw' '$PICO/engram/*.bin' '${MODEL_SNAPSHOT:-/nonexistent}/*.safetensors'"
  bash -c "python3 '$BIN/evict_cache.py' $(fleet_model_files 0) $files"
  r=1
  for w in "${FLEET_WORKERS[@]}"; do
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$w" "python3 - $(fleet_model_files $r) $files" < "$BIN/evict_cache.py"
    r=$((r + 1))
  done
  # then every box's whole page cache (clean pages only): builds,
  # profiles and tools leave GiBs cached that the files above do not cover. It goes on if the drop is refused.
  local drop='sync; echo 3 > /proc/sys/vm/drop_caches'
  sudo -n sh -c "$drop" || log "the page-cache drop was refused here (going on)"
  for w in "${FLEET_WORKERS[@]}"; do
    "${SSH[@]}" "$w" "sudo -n sh -c '$drop'" || log "the page-cache drop was refused on $w (going on)"
  done
  # then the kernel compacts the free memory
  local compact='echo 1 > /proc/sys/vm/compact_memory'
  sudo -n sh -c "$compact" || log "the memory compaction was refused here (going on)"
  for w in "${FLEET_WORKERS[@]}"; do
    "${SSH[@]}" "$w" "sudo -n sh -c '$compact'" || log "the memory compaction was refused on $w (going on)"
  done
  kernel_compaction off
  # then the memory a rank needs on every box: MemFree, what the GPU can take (MemAvailable counts the cache too)
  a=$(awk '/^MemFree:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  [ "${a:-0}" -ge "${MIN_AVAIL_GIB:-100}" ] || low="rank 0 ${a} GiB"
  for w in "${FLEET_WORKERS[@]}"; do
    a=$("${SSH[@]}" "$w" "awk '/^MemFree:/ { printf \"%d\", \$2 / 1048576 }' /proc/meminfo")
    [ "${a:-0}" -ge "${MIN_AVAIL_GIB:-100}" ] || low="$low${low:+, }$w ${a:-?} GiB"
  done
  [ -z "$low" ] || die "MemFree under ${MIN_AVAIL_GIB:-100} GiB after the cache drop on $low (another model loaded, or other files cached?)"
  # the SSD cache files of every tag on every box (the serving start's offer is what they leave of the disk): a note
  cache_note
  # ranks 1-3, then the unit's ExecStart runs rank 0. Only the rank goes to the background, every descriptor of it away
  # from ssh's (an & over the whole && chain keeps a shell holding ssh's output: ssh then waits for the rank to end)
  rm -f "$RUN/engine.sock"
  r=1
  for w in "${FLEET_WORKERS[@]}"; do
    # every earlier run's log is kept under its own end time (the last 20 of them), so no start can take a crashed run's log away
    "${SSH[@]}" "$w" "cd dsgb10 && f=logs/rank.$r.log && { [ ! -s \$f ] || mv -f \$f logs/rank.$r.\$(date -r \$f +%Y%m%d-%H%M%S).log; } && { ls -t logs/rank.$r.2*.log 2>/dev/null | tail -n +21 | xargs -r rm -f; } && { setsid nohup bin/$NAME --rank $r $(engine_args) >> \$f 2>&1 < /dev/null & }" ||
      { bash -c "$(reap_text 0)"; die "starting rank $r on $w failed"; }
    r=$((r + 1))
  done
  log "ranks 1-3 started; rank 0 next: bin/$NAME --rank 0 $(engine_args)"
}

# the engine serves once rank 0's socket is there (dsfront connects to it); rank 0 must still be running
ready() {
  local pid i
  for ((i = 0; i < 3600; i++)); do
    # read every time: systemd reports MainPID 0 once rank 0 has exited, and "kill -0 0" would test this script's own group
    pid=$(systemctl --user show -p MainPID --value pico-engine.service)
    [ -S "$RUN/engine.sock" ] && { log "rank 0 (pid $pid) listens on $RUN/engine.sock"; return 0; }
    [[ $pid =~ ^[1-9][0-9]*$ ]] && kill -0 "$pid" 2> /dev/null || die "rank 0 exited before it served"
    sleep 0.5
  done
  die "rank 0 did not listen within 30 minutes"
}

# after rank 0 ended (it stops ranks 1-3 itself on a planned stop): what is left, on every box
reap() {
  load_fleet
  local w
  kernel_compaction back  # first: a hanging worker must not keep it from the others
  for w in "${FLEET_WORKERS[@]}"; do "${SSH[@]}" "$w" "$(reap_text 10)" || true; done
  bash -c "$(reap_text 0)" || true
  rm -f "$RUN/engine.sock"
}

# the built binaries (SRC_TREE: the ds41f-4xgx10-switchless folder after its builds), the confidence network, the clock tool
# (tools/gpu-clock in that folder) and the units into place (the abliteration files are built into ~/dsgb10/ablit on rank 0 by setup.sh; prepare copies them to the workers)
do_install() {
  local src=${1:?install SRC_TREE}
  local here; here=$(cd "$(dirname "$0")" && pwd)
  # everything this install copies must be there before anything is changed
  local f
  for f in "$src/engine/build/server/$NAME" "$src/frontend/target/release/dsfront" "$src/engine/server/fleet.sh" "$src/engine/server/tools/evict_cache.py" \
           "$src/tools/stack4/cfmlp_cml.bin" "$src/tools/gpu-clock" "$src/tools/wait-addr" "$here/pico-engine.service" "$here/pico-front.service" \
           "$here/pico-media.service" "$here/pico-memlimit/pico_memlimit.py" "$here/pico-memlimit.service" "$here/pico-memlimit.rank0.json.example"; do
    [ -r "$f" ] || die "$f is missing: build it first (nothing was installed)"
  done
  [ -r "$BIN/fleet.conf" ] || die "put your fleet file at $BIN/fleet.conf (deploy/fleet.conf.example)"
  mkdir -p "$BIN" "$RUN" "$LOGS" "$HOME/.config/systemd/user"
  # an install killed between its two renames (below) left the new engine beside the old front-end, whose .prev copies are right: it is finished
  # first, so that the copies made next are of a pair that belongs together. Its front-end carries the checksum of the engine it belongs to
  if [ -e "$BIN/$NAME" ]; then
    f=$BIN/dsfront.for-$(md5sum < "$BIN/$NAME" | cut -d' ' -f1)
    [ ! -e "$f" ] || mv -f "$f" "$BIN/dsfront"
  fi
  rm -f "$BIN"/dsfront.for-*
  # both binaries are copied whole beside the installed ones; a copy cut off (a full disk, a kill) has changed nothing that is installed
  install -m 755 "$src/engine/build/server/$NAME" "$BIN/$NAME.new"
  install -m 755 "$src/frontend/target/release/dsfront" "$BIN/dsfront.new"
  # what runs now is kept for a rollback (docs/operations.md, Rollback): the engine, the front-end and pico.env as .prev,
  # all three together and only when a binary changes, so that installing the same build again keeps the earlier copies
  if { [ -e "$BIN/$NAME" ] && ! cmp -s "$BIN/$NAME.new" "$BIN/$NAME"; } ||
     { [ -e "$BIN/dsfront" ] && ! cmp -s "$BIN/dsfront.new" "$BIN/dsfront"; }; then
    for f in "$BIN/$NAME" "$BIN/dsfront" "$PICO/pico.env"; do [ ! -e "$f" ] || { cp -p "$f" "$f.prev.tmp" && mv -f "$f.prev.tmp" "$f.prev"; }; done
    log "kept what ran as $BIN/$NAME.prev, $BIN/dsfront.prev and $PICO/pico.env.prev"
  fi
  f=$BIN/dsfront.for-$(md5sum < "$BIN/$NAME.new" | cut -d' ' -f1)
  mv -f "$BIN/dsfront.new" "$f"
  mv -f "$BIN/$NAME.new" "$BIN/$NAME"
  mv -f "$f" "$BIN/dsfront"
  install -m 644 "$src/engine/server/fleet.sh" "$BIN/fleet.sh"
  install -m 644 "$src/engine/server/tools/evict_cache.py" "$BIN/evict_cache.py"
  install -m 644 "$src/tools/stack4/cfmlp_cml.bin" "$BIN/cfmlp_cml.bin"
  install -m 755 "$src/tools/gpu-clock" "$BIN/gpu-clock"
  install -m 755 "$src/tools/wait-addr" "$BIN/wait-addr"  # pico-front.service's ExecStartPre
  install -m 755 "$0" "$BIN/pico-ctl.sh"
  install -m 644 "$here/pico-engine.service" "$HOME/.config/systemd/user/pico-engine.service"
  install -m 644 "$here/pico-front.service" "$HOME/.config/systemd/user/pico-front.service"
  install -m 644 "$here/pico-media.service" "$HOME/.config/systemd/user/pico-media.service"
  # the memory-limit helper (images: the engine moves the media worker's and dsfront's limits through it), and on this Spark,
  # rank 0's, its config with dsfront's range; an existing config is kept
  install -m 755 "$here/pico-memlimit/pico_memlimit.py" "$BIN/pico_memlimit.py"
  install -m 644 "$here/pico-memlimit.service" "$HOME/.config/systemd/user/pico-memlimit.service"
  # the socket in $HOME, where the engine's served --memlimit-socket (~/dsgb10/run/pico-memlimit.sock) looks
  [ -r "$PICO/pico-memlimit.json" ] || sed "s|<home>|$HOME|g" "$here/pico-memlimit.rank0.json.example" > "$PICO/pico-memlimit.json"
  systemctl --user daemon-reload
  log "installed in $BIN and ~/.config/systemd/user (enabled: none, started: none)"
}

status() {
  systemctl --user --no-pager status pico-engine.service pico-front.service pico-media.service pico-memlimit.service | sed -n '1,40p'
}

case "${1:-}" in
  prepare) prepare ;;
  ready) ready ;;
  reap) reap ;;
  install) shift; do_install "$@" ;;
  status) status ;;
  cache) load_fleet; cache_note ;;
  drop-tag) shift; drop_tag "$@" ;;
  tag-files) shift; tag_files "$@" ;;
  *) die "prepare | ready | reap | install SRC_TREE | status | cache | drop-tag TAG | tag-files TAG" ;;
esac
