#!/usr/bin/env bash
# The service units of the front end and the engine raise the open-file limit: systemd's default soft limit is 1,024, and the front
# end holds a descriptor for every client connection, up to 256 more for connections that linger after their answer (linger.rs), and
# one for every connection to the engine and the media workers; the engine's ranks hold a descriptor for every file, socket and
# mapping they keep open.
#   bash tools/test-unit-limits.sh [UNIT_DIR]    (the RED: a unit without LimitNOFILE must FAIL)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/../../deploy}
MIN=65536
fails=0
for u in pico-front.service pico-engine.service; do
  f="$DIR/$u"
  v=$(awk '/^\[/ { sec = $0 } sec == "[Service]" && /^LimitNOFILE=/ { sub(/^LimitNOFILE=/, ""); print; exit }' "$f" 2>/dev/null)
  if [[ $v =~ ^[0-9]+$ ]] && [ "$v" -ge $MIN ]; then
    echo "ok   $u: LimitNOFILE=$v"
  else
    echo "FAIL $u: LimitNOFILE in [Service] is '${v:-unset}', at least $MIN wanted"
    fails=$((fails + 1))
  fi
done
echo "test-unit-limits: $fails failed"
[ "$fails" = 0 ]
