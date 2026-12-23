#!/usr/bin/env bash
# tools/bench/readme-bench.sh: the README's measured-results table (all of it but the exact-replies row), taken
# the way it was taken, against a running pico.
#
#   tools/bench/readme-bench.sh OUT_DIR
#
# Run it on rank 0 after a clean boot of all four Sparks, with nothing else using the engine (the README's numbers: a boot of
# all four, the GPU clock at 2,200 MHz, the served settings with --pool-free-gib 3). Each test runs once to warm (into OUT_DIR/warm: the Engram cache,
# the copy learner and the step graphs fill), then is measured: three times for the tests with several users, once for the
# others. Every test sends the same seeded prompts as the README's run (its seed comes from its name), so another engine
# decodes the same texts on the same host; the long cold prompts are cut from the Python files installed on the host, so another
# install gives other text of the same kind. At the end tools/bench/summary.py prints the README's table. About 3 hours (the tests
# before longctx about 1 h 45 min, longctx two passes of about half an hour).
# A test that writes records of its own (the edit sessions append to turns.jsonl and tasks.jsonl) names its folder with @PASS@,
# which is OUT_DIR/warm in the warm pass and OUT_DIR in the measured one: the table counts the measured pass alone.
# The lossy MoE re-route's column: turn on SPEED PROFILE on the dashboard, then run the 16- and 32-user tests into
# another folder with TESTS="chat16 distinct16 copies16 chat32 distinct32 copies32".
# The longctx test sizes its prompts with the model's tokenizer: it needs the Python package `tokenizers` (pip install tokenizers; 0.x, tested
# 0.23.3, or 1.x, tested 1.0.0) and the tokenizer file; before the first test the script checks that the package imports, the file
# loads, encodes and cuts a text at a token, and each size fits the served window with its replies.
# Settings: PICO_URL (http://127.0.0.1:8000/v1), PICO_KEY_FILE (~/dsgb10/api-key), PICO_MODEL, TESTS, and for longctx PICO_TOKENIZER
# (~/dsgb10/model/tokenizer.json) and LONGCTX_TOKENS (1000000,2050000,4150000: each needs a served window that holds it).
# tools/bench/readme-run/ holds the README's runs: exact/ and lossy-moe-reroute/ were made this way; longctx-1217/ came from an earlier build, not by this
# script; rerun-1223/ is a later run of c1, prefill, interleave, edit and longctx.
set -euo pipefail

OUT=${1:?usage: tools/bench/readme-bench.sh OUT_DIR}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TB=$REPO/tools/bench                          # bench.py (the users' tests), interleave_bench.py, summary.py
BENCH=$REPO/ds41f-4xgx10-switchless/bench     # bench.py's cold-prompt and edit-session modes
URL=${PICO_URL:-http://127.0.0.1:8000/v1}
KEY=${PICO_KEY_FILE:-$HOME/dsgb10/api-key}
MODEL=${PICO_MODEL:-deepseek-v4.1-flash-1214}
TESTS=${TESTS:-c1 chat16 distinct16 distinct12 distinct24 copies16 chat32 distinct32 copies32 interleave16 interleave prefill edit longctx}
TOKENIZER=${PICO_TOKENIZER:-$HOME/dsgb10/model/tokenizer.json}   # longctx sizes its prompts with the model's own tokenizer
LONGCTX_TOKENS=${LONGCTX_TOKENS:-1000000,2050000,4150000}       # each needs a served window that holds it
export DSGB10_KEY_FILE=$KEY DSGB10_MODEL=$MODEL BENCH_LONG=1 BENCH_MAX_TOKENS=2048   # replies of 1-2K tokens

say() { printf '%s  %s\n' "$(date +%T)" "$*" | tee -a "$OUT/run.log"; }
[[ -r $KEY ]] || { echo "no API key file at $KEY (PICO_KEY_FILE)" >&2; exit 1; }
curl -sf "${URL%/v1}/health" > /dev/null || { echo "pico does not answer at $URL (PICO_URL)" >&2; exit 1; }
# what a test needs from the host is checked before the first test: longctx runs last, and a missing package would stop the run after
# hours of the others, with no table
if [[ " $(printf '%s ' $TESTS) " == *" longctx "* ]]; then  # TESTS split as the loop below splits it (any whitespace)
  python3 -c 'import tokenizers' 2> /dev/null ||
    { echo "the longctx test needs the Python package tokenizers, 0.x (tested 0.23.3) or 1.x (tested 1.0.0): pip install tokenizers, or leave longctx out of TESTS" >&2; exit 1; }
  [[ -r $TOKENIZER ]] || { echo "no tokenizer file at $TOKENIZER (PICO_TOKENIZER)" >&2; exit 1; }
  # the file loads, and encodes and cuts as longctx_tg.py will (tokenizers 1.0's Tokenizer alone has no encode); the last line of
  # the error is shown
  err=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[2]); from longctx_bench import load_tokenizer, text_through
t = load_tokenizer(sys.argv[1]); s = "def f(x):\n    return x  # \u00e9\u65e5\n"; e = t.encode(s, add_special_tokens=False)
assert text_through(t, s, e, len(e.ids)) == s, "a cut at the last token is not the whole text"' "$TOKENIZER" "$TB" 2>&1) ||
    { echo "the tokenizer file $TOKENIZER does not load, does not encode, or (tokenizers 1.x) does not decode a text back (PICO_TOKENIZER): ${err##*$'\n'}" >&2; exit 1; }
  # every size must fit the served window (the models route's max_model_len), or the largest fails last, hours in
  # the key goes to curl as a header file on standard input, never on its command line
  win=$(printf 'Authorization: Bearer %s\n' "$(cat "$KEY")" | curl -sf -H @- "$URL/models" | python3 -c 'import sys, json
w = [m.get("max_model_len") or 0 for m in json.load(sys.stdin)["data"] if m["id"] == sys.argv[1]]; print(min(w) if w else 0)' "$MODEL" 2> /dev/null) || win=0  # not reported: no check
  [[ $win =~ ^[0-9]+$ ]] || win=0
  if [[ ${win:-0} -gt 0 ]]; then
    for n in ${LONGCTX_TOKENS//,/ }; do
      (( n + 2048 < win )) || { echo "longctx size $n and its 2,048-token replies do not fit the served window of $win tokens (LONGCTX_TOKENS)" >&2; exit 1; }
    done
  fi
fi
mkdir -p "$OUT/warm"

# one test: once into warm/ (not counted), then measured; BENCH_SEED = the test's own number times 10 plus the run (0 = warm).
# @PASS@ in an argument becomes the folder of the pass: OUT/warm for the warm pass, OUT for a measured one.
measure() {  # name runs command...
  local name=$1 runs=$2 base r label; shift 2
  local warm=("${@//@PASS@/"$OUT/warm"}") meas=("${@//@PASS@/"$OUT"}")  # quoted: an & in OUT is no pattern match (bash 5.2)
  base=$(( $(printf %s "$name" | cksum | cut -d' ' -f1) % 100000 ))
  say "$name: warming"
  BENCH_SEED=$(( base * 10 )) BENCH_DUMP=$OUT/warm/texts.txt "${warm[@]}" > "$OUT/warm/$name.txt" 2>&1
  for (( r = 1; r <= runs; r++ )); do
    label=$name; (( runs == 1 )) || label=$name-$r
    BENCH_SEED=$(( base * 10 + r )) BENCH_DUMP=$OUT/texts.txt "${meas[@]}" > "$OUT/$label.txt" 2>&1
    say "$label: $(grep -v '^\s*$' "$OUT/$label.txt" | tail -1 | cut -c1-160)"
  done
}

for t in $TESTS; do
  case $t in
    c1)            measure c1 1 python3 "$TB/bench.py" "$URL/chat/completions" c1 27 ;;
    chat*)         measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" chat "${t#chat}" ;;
    distinct*)     measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" distinct "${t#distinct}" ;;
    copies*)       measure "$t" 3 python3 "$TB/bench.py" "$URL/chat/completions" copies "${t#copies}" ;;
    interleave16)  measure interleave16 3 python3 "$TB/interleave_bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" \
                     --bench-dir "$BENCH" --decoders 16 --dec-tokens 4096 --long-k 200 ;;
    interleave)    measure interleave 1 python3 "$TB/interleave_bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" \
                     --bench-dir "$BENCH" --long-k 200,900 --out "$OUT/interleave.json" ;;
    prefill)       measure prefill 1 python3 "$BENCH/bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" --modes prefill \
                     --prefill-lens 32,128,256,512,900 --reps 2 --out "$OUT/prefill.json" ;;
    edit)          measure edit 1 python3 "$BENCH/bench.py" --url "$URL" --key-file "$KEY" --model "$MODEL" --modes edit \
                     --edit-spec "$BENCH/edit_bench_f211791.json" --edit-repo "$REPO" --edit-thinking off,high --edit-repeats 3 \
                     --edit-temperature 1.0 --edit-seed 100000 --edit-out @PASS@/edit ;;
    longctx)       measure longctx 1 python3 "$TB/longctx_tg.py" --url "$URL" --key-file "$KEY" --model "$MODEL" \
                     --tokenizer "$TOKENIZER" --tokens "$LONGCTX_TOKENS" --out @PASS@/longctx.json ;;
    *)             say "no test named $t"; exit 1 ;;
  esac
done
python3 "$TB/summary.py" "$OUT"
