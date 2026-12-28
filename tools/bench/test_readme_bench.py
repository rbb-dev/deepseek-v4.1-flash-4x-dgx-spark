"""Host tests of tools/bench/readme-bench.sh, summary.py and longctx_tg.py. No engine and no Spark: copies of the tools beside
stand-in clients, and for the long-context test the real longctx_tg.py against a small fake OpenAI server (with a prefix cache) and a
stand-in `tokenizers` module (4 characters a token).

- the edit test's warm pass and measured pass write into different folders, so the table counts the measured pass alone (the edit
  bench opens its records for append);
- the longctx test's two passes send different prompts (the measured pass is cold: the same prompt twice would be read from the
  cache), the tokenizer and sizes defaults reach the tool, and a missing `tokenizers` package or tokenizer file stops the run
  before the first test;
- summary.py prints the long-context rows from a run's longctx.json (or the older longctxtg text).

    python3 -m unittest test_readme_bench -v        or        python3 test_readme_bench.py
"""
import glob
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

STAND_IN = '''import argparse, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--edit-out", required=True)
a, _ = ap.parse_known_args()
os.makedirs(a.edit_out, exist_ok=True)
with open(os.path.join(a.edit_out, "tasks.jsonl"), "a") as f:
    f.write(json.dumps({"run": "edit", "thinking": "off", "rep": 0, "task": "t", "passed": True, "turns": 1}) + "\\n")
with open(os.path.join(a.edit_out, "turns.jsonl"), "a") as f:
    f.write(json.dumps({"run": "edit", "thinking": "off", "rep": 0, "task": "t", "turn": 0, "completion_tokens": 100,
                        "t_first": 0.2, "t_end": 1.0}) + "\\n")
print("edit off t rep 0: 1 turns (read), checks 1/1, 1.0 s")
'''

# a stand-in longctx_tg.py: writes its result in the real file's shape, with the arguments and the seed it was given added
LONGCTX_STAND_IN = '''import argparse, json, os, sys
ap = argparse.ArgumentParser()
for n in ("--url", "--key-file", "--model", "--tokenizer", "--tokens", "--out"):
    ap.add_argument(n, required=True)
a = ap.parse_args()
with open(a.out, "w") as f:
    json.dump([{"target": 1000000, "cold": {"prompt_tokens": 1000256, "ttft_s": 90.0, "cached": 0}, "prefill_tok_s": 11000.0,
                "tg_chat_median": 80.0, "tg_code_median": 150.0, "requests": {"chat": [{}] * 9, "code": [{}] * 9},
                "argv": sys.argv[1:], "seed": os.environ.get("BENCH_SEED")}], f)
print("1,000,000: TG after it, chat 80.0 / code 150.0 tok/s (medians of 9)")
'''

# the `tokenizers` module longctx_tg.py imports: 4 characters a token, the offsets of each token
TOKENIZERS_STUB = '''class _Enc:
    def __init__(self, text):
        n = -(-len(text) // 4)
        self.ids = list(range(n))
        self.offsets = [(i * 4, min(i * 4 + 4, len(text))) for i in range(n)]


class Tokenizer:
    @classmethod
    def from_file(cls, path):
        return cls()

    def encode(self, text, add_special_tokens=True):
        return _Enc(text)
'''
# tokenizers 1.0 as longctx_bench.py meets it: the Tokenizer has no encode, compile() returns what encodes (one token a character)
# and decodes, and the encoding has no offsets
TOKENIZERS_1X_STUB = '''class _Enc:
    def __init__(self, text):
        self.ids = [ord(c) for c in text]


class _Compiled:
    def encode(self, text, *, add_special_tokens=True):
        return _Enc(text)

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class Tokenizer:
    @classmethod
    def from_file(cls, path):
        return cls()

    def compile(self):
        return _Compiled()
'''
# its decode does not give the text back (a normalizer, say); a file that does not load; offsets whose last token ends one short
TOKENIZERS_1X_LOSSY = TOKENIZERS_1X_STUB.replace('return "".join(chr(i) for i in ids)', 'return "".join(chr(i) for i in ids).upper()')
TOKENIZERS_NOT_A_FILE = TOKENIZERS_1X_STUB.replace("        return cls()", '        raise ValueError("not a tokenizer.json")')
TOKENIZERS_SHORT_OFFSETS = TOKENIZERS_STUB.replace("min(i * 4 + 4, len(text)))", "min(i * 4 + 4, len(text)) - (i == n - 1))")
TOKENIZERS_MISSING = 'raise ImportError("No module named tokenizers (the stand-in for a host without it)")\n'
# the fake server answers in no time and the tool sleeps 10 s between sizes: no sleeping in the tool under test
NO_SLEEP = "import time\ntime.sleep = lambda s: None\n"


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def common_prefix(a, b):
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:  # slices compare at C speed
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class Tree:
    """A temporary repository layout holding copies of the tools, the files readme-bench.sh checks, and the environment it runs in."""

    def __init__(self, cleanup, run="run", tools=("readme-bench.sh", "summary.py"), url=None):
        self.root = tempfile.mkdtemp()
        cleanup(shutil.rmtree, self.root)
        self.tb = os.path.join(self.root, "tools", "bench")
        os.makedirs(self.tb)
        os.makedirs(os.path.join(self.root, "ds41f-4xgx10-switchless", "bench"))
        for name in tools:
            shutil.copy(os.path.join(HERE, name), os.path.join(self.tb, name))
        os.makedirs(os.path.join(self.root, "api"))
        open(os.path.join(self.root, "api", "health"), "w").close()  # curl -sf file://.../health answers
        self.key = os.path.join(self.root, "key")
        write(self.key, "k\n")
        self.home = os.path.join(self.root, "home")
        self.tokenizer = os.path.join(self.home, "dsgb10", "model", "tokenizer.json")
        write(self.tokenizer, "{}\n")
        self.pythonpath = os.path.join(self.root, "pythonpath")
        self.url = url or "file://%s/api/v1" % self.root
        self.out = os.path.join(self.root, run, "exact")
        os.makedirs(self.out)

    def env(self, **more):
        env = dict(os.environ, PICO_URL=self.url, PICO_KEY_FILE=self.key, HOME=self.home, PYTHONPATH=self.pythonpath)
        for k in ("PICO_TOKENIZER", "LONGCTX_TOKENS", "TESTS", "BENCH_SEED", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env.pop(k, None)  # a proxy would carry the tests' localhost requests away
        env["no_proxy"] = env["NO_PROXY"] = "127.0.0.1,localhost"
        env.update(more)
        return env

    def run(self, **env):
        return subprocess.run(["bash", os.path.join(self.tb, "readme-bench.sh"), self.out], env=self.env(**env),
                              capture_output=True, text=True, timeout=300)


class EditPassTests(unittest.TestCase):
    RUN = "run"  # the folder of the run beside SUMMARY.md; its name is part of every path the script builds

    def setUp(self):
        self.t = Tree(self.addCleanup, self.RUN)
        write(os.path.join(self.t.root, "ds41f-4xgx10-switchless", "bench", "bench.py"), STAND_IN)
        self.out = self.t.out
        self.run_result = self.t.run(TESTS="edit")

    def test_the_script_ran(self):
        self.assertEqual(self.run_result.returncode, 0, self.run_result.stdout + self.run_result.stderr)

    def test_the_measured_pass_has_its_own_records(self):
        self.assertEqual(len(rows(os.path.join(self.out, "edit", "tasks.jsonl"))), 1)
        self.assertEqual(len(rows(os.path.join(self.out, "edit", "turns.jsonl"))), 1)

    def test_the_warm_pass_keeps_its_records_apart(self):
        self.assertEqual(len(rows(os.path.join(self.out, "warm", "edit", "tasks.jsonl"))), 1)
        self.assertEqual(len(rows(os.path.join(self.out, "warm", "edit", "turns.jsonl"))), 1)

    def test_the_table_counts_the_measured_pass_alone(self):
        with open(os.path.join(self.t.root, self.RUN, "SUMMARY.md")) as f:
            table = f.read()
        self.assertIn("1 turns, tasks passed 1/1", table)


class EditPassInAFolderWithOddCharactersTests(EditPassTests):
    """An & in OUT_DIR is a replacement text in bash 5.2's ${x//a/b} unless it is quoted; a space must stay one word."""
    RUN = "r&d 1&2"


class LongctxForwardingTests(unittest.TestCase):
    """readme-bench.sh's longctx test with a stand-in tool: what reaches it, and what stops the run before it."""

    def setUp(self):
        self.t = Tree(self.addCleanup, tools=("readme-bench.sh", "summary.py", "longctx_bench.py"))  # the script's tokenizer check imports it
        write(os.path.join(self.t.tb, "longctx_tg.py"), LONGCTX_STAND_IN)
        write(os.path.join(self.t.pythonpath, "tokenizers", "__init__.py"), TOKENIZERS_STUB)
        write(os.path.join(self.t.root, "ds41f-4xgx10-switchless", "bench", "bench.py"), STAND_IN)

    def got(self, path):
        with open(path) as f:
            return json.load(f)[0]

    def test_each_pass_writes_its_own_result(self):
        mine = os.path.join(self.t.root, "my-tokenizer.json")
        write(mine, "{}\n")
        r = self.t.run(TESTS="longctx", PICO_TOKENIZER=mine, LONGCTX_TOKENS="1000000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        warm = self.got(os.path.join(self.t.out, "warm", "longctx.json"))
        meas = self.got(os.path.join(self.t.out, "longctx.json"))
        self.assertNotEqual(warm["seed"], meas["seed"])  # the measured pass is told another seed
        for d in (warm, meas):
            self.assertIn(mine, d["argv"])
            self.assertIn("1000000", d["argv"])

    def test_a_size_past_the_served_window_stops_the_run_first(self):
        mine = os.path.join(self.t.root, "my-tokenizer.json")
        write(mine, "{}\n")
        # the models route (here a file the file:// URL reads) reports a window of 1.5M tokens
        write(os.path.join(self.t.root, "api", "v1", "models"),
              json.dumps({"data": [{"id": "deepseek-v4.1-flash-1214", "max_model_len": 1500000}]}) + "\n")
        r = self.t.run(TESTS="c1 longctx", PICO_TOKENIZER=mine, LONGCTX_TOKENS="1000000,2050000")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("2050000 and its 2,048-token replies do not fit the served window of 1500000", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.t.out, "warm", "c1.txt")), "no test ran before the refusal")
        r = self.t.run(TESTS="longctx", PICO_TOKENIZER=mine, LONGCTX_TOKENS="1000000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_window_the_route_leaves_empty_is_no_check(self):
        mine = os.path.join(self.t.root, "my-tokenizer.json")
        write(mine, "{}\n")
        write(os.path.join(self.t.root, "api", "v1", "models"),
              json.dumps({"data": [{"id": "deepseek-v4.1-flash-1214", "max_model_len": None}]}) + "\n")
        r = self.t.run(TESTS="longctx", PICO_TOKENIZER=mine, LONGCTX_TOKENS="1000000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_defaults_reach_the_tool(self):
        # PICO_TOKENIZER and LONGCTX_TOKENS unset: the model's tokenizer where the setup links it, the README's three sizes
        r = self.t.run(TESTS="longctx")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for path in (os.path.join(self.t.out, "warm", "longctx.json"), os.path.join(self.t.out, "longctx.json")):
            argv = self.got(path)["argv"]
            self.assertEqual(argv[argv.index("--tokenizer") + 1], self.t.tokenizer)
            self.assertEqual(argv[argv.index("--tokens") + 1], "1000000,2050000,4150000")

    def refused(self, stub, why):
        write(os.path.join(self.t.pythonpath, "tokenizers", "__init__.py"), stub)
        r = self.t.run(TESTS="edit longctx")
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PICO_TOKENIZER", r.stderr)
        self.assertIn(why, r.stderr)  # the pre-flight's own last line, not only its message
        self.assertFalse(os.path.exists(os.path.join(self.t.out, "warm")), "a test ran before the check")

    def test_a_tokenizers_1_x_that_compiles_and_decodes_passes_the_check(self):
        # the Tokenizer has no encode and the encoding no offsets: the check passes through compile() and decode
        write(os.path.join(self.t.pythonpath, "tokenizers", "__init__.py"), TOKENIZERS_1X_STUB)
        r = self.t.run(TESTS="longctx")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_decode_that_does_not_give_the_text_back_stops_the_run(self):
        self.refused(TOKENIZERS_1X_LOSSY, "does not give back the text")

    def test_a_tokenizer_file_that_does_not_load_stops_the_run(self):
        self.refused(TOKENIZERS_NOT_A_FILE, "not a tokenizer.json")

    def test_offsets_that_cut_short_stop_the_run(self):
        # 0.x: the cut at the last token must be the whole text
        self.refused(TOKENIZERS_SHORT_OFFSETS, "AssertionError")

    def test_a_missing_tokenizers_package_stops_the_run_before_any_test(self):
        write(os.path.join(self.t.pythonpath, "tokenizers", "__init__.py"), TOKENIZERS_MISSING)
        r = self.t.run(TESTS="edit longctx")  # edit comes first and would run for the first minutes of a real run
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("tokenizers", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.t.out, "warm")), "a test ran before the check")
        self.assertFalse(os.path.exists(os.path.join(self.t.out, "run.log")))

    def test_a_missing_tokenizer_file_stops_the_run_before_any_test(self):
        r = self.t.run(TESTS="edit longctx", PICO_TOKENIZER=os.path.join(self.t.root, "no-such-tokenizer.json"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("PICO_TOKENIZER", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.t.out, "warm")), "a test ran before the check")

    def test_the_package_is_not_needed_without_the_longctx_test(self):
        write(os.path.join(self.t.pythonpath, "tokenizers", "__init__.py"), TOKENIZERS_MISSING)
        r = self.t.run(TESTS="edit")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class FakeServer:
    """An OpenAI-style chat endpoint on localhost that logs every request and caches prompt prefixes: `cached_tokens` is the
    longest prefix (in 4-character tokens) shared with any earlier request, as the engine's cache would report it."""

    def __init__(self):
        self.log, self.seen, self.lock = [], [], threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, format, *args):  # noqa: A002 (the base class's parameter name)
                pass

            def do_GET(self):  # /health
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                msgs = body["messages"]
                text = "".join(m["content"] for m in msgs)
                prompt = sum(-(-len(m["content"]) // 4) for m in msgs) + 4  # the stub tokenizer's count, and 4 for the template
                with outer.lock:
                    cached = min(prompt, max([common_prefix(text, s) for s in outer.seen] or [0]) // 4)
                    outer.seen.append(text)
                    outer.log.append({"first": msgs[0]["content"], "messages": len(msgs), "max_tokens": body["max_tokens"],
                                      "stream": bool(body.get("stream")), "prompt_tokens": prompt, "cached": cached,
                                      "last": msgs[-1]["content"]})
                usage = {"prompt_tokens": prompt, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": cached}}
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if not body.get("stream") else "text/event-stream")
                self.end_headers()
                if not body.get("stream"):
                    self.wfile.write(json.dumps({"usage": usage, "choices": [{"message": {"content": "ok"}}]}).encode())
                    return
                for piece in ("o", "k", "o", "k"):
                    self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\ndata: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def run_real_longctx(cleanup, transform=lambda source: source, tokens="20000"):
    """readme-bench.sh's longctx test (warm pass, then measured pass) with the real longctx_tg.py, `transform` applied to its source,
    against the fake server. Returns what the server saw, per pass, and the measured pass's longctx.json."""
    server = FakeServer()
    cleanup(server.stop)
    t = Tree(cleanup, url=server.url, tools=("readme-bench.sh", "summary.py", "longctx_tg.py", "longctx_bench.py", "bench.py"))
    with open(os.path.join(t.tb, "longctx_tg.py")) as f:
        source = f.read()
    changed = transform(source)
    write(os.path.join(t.tb, "longctx_tg.py"), changed)
    write(os.path.join(t.pythonpath, "tokenizers", "__init__.py"), TOKENIZERS_STUB)
    write(os.path.join(t.pythonpath, "sitecustomize.py"), NO_SLEEP)
    r = t.run(TESTS="longctx", LONGCTX_TOKENS=tokens)
    if r.returncode:
        raise AssertionError("readme-bench.sh failed: " + r.stdout[-2000:] + r.stderr[-2000:])
    colds = [i for i, x in enumerate(server.log) if x["max_tokens"] == 256 and x["messages"] == 1]
    if len(colds) != 2:
        raise AssertionError("want one cold read a pass, the server saw %d" % len(colds))
    with open(os.path.join(t.out, "longctx.json")) as f:
        result = json.load(f)
    return {"warm": server.log[colds[0]:colds[1]], "measured": server.log[colds[1]:], "result": result,
            "source_changed": changed != source}


@unittest.skipUnless(glob.glob("/usr/lib/python3*/**/*.py", recursive=True), "longctx_tg.py cuts its documents from the host's Python files")
class RealLongctxToolTests(unittest.TestCase):
    """The real longctx_tg.py under readme-bench.sh, against a fake server: the property that matters is that the measured pass
    reads a cold prompt (an earlier pass's document in the cache once made the measured pass 99.9 % cached)."""

    SEED_LINE = 'run_seed = int(os.environ.get("BENCH_SEED", "0") or 0)'

    @classmethod
    def setUpClass(cls):
        cls.real = run_real_longctx(cls.addClassCleanup)

        def drop_the_seed(source):
            if cls.SEED_LINE not in source:
                raise AssertionError("longctx_tg.py's seed handling moved: update this test")
            return source.replace(cls.SEED_LINE, "run_seed = 0")
        cls.without_seed = run_real_longctx(cls.addClassCleanup, drop_the_seed)

    def colds(self, run):
        return run["warm"][0], run["measured"][0]

    def test_the_two_passes_read_different_documents(self):
        warm, meas = self.colds(self.real)
        self.assertEqual((warm["messages"], meas["messages"]), (1, 1))
        self.assertGreater(len(warm["first"]), 50000)  # a document of the asked size, not a stub of it
        self.assertLess(common_prefix(warm["first"], meas["first"]), 64)  # not even the tag is shared

    def test_the_measured_pass_is_cold_to_the_engine(self):
        warm, meas = self.colds(self.real)
        self.assertLess(meas["cached"], 0.01 * meas["prompt_tokens"])
        cold = self.real["result"][0]["cold"]
        self.assertLess(cold["cached"], 0.01 * cold["prompt_tokens"])  # and the tool's own JSON says so

    def test_the_asked_size_and_the_default_number_of_replies_reach_the_server(self):
        warm, meas = self.colds(self.real)
        self.assertAlmostEqual(meas["prompt_tokens"], 20000, delta=200)
        for run in ("warm", "measured"):
            follow = [x for x in self.real[run] if x["max_tokens"] == 2048]
            self.assertEqual(len(follow), 18)  # 9 chat and 9 code requests, the README's one-user kinds
            self.assertEqual(sum(1 for x in follow if x["last"].endswith(" Answer in about 1,500 words.")), 9)
        self.assertEqual(self.real["result"][0]["target"], 20000)

    def test_the_test_sees_a_tool_that_drops_the_seed(self):
        # the instrument check: without the seed both passes read the same document and the second comes from the cache
        self.assertTrue(self.without_seed["source_changed"])
        warm, meas = self.colds(self.without_seed)
        self.assertEqual(warm["first"], meas["first"])
        self.assertGreater(meas["cached"], 0.99 * meas["prompt_tokens"])
        self.assertGreater(self.without_seed["result"][0]["cold"]["cached"], 0.99 * meas["prompt_tokens"])


# the lines of an earlier run's longctxtg text (the README's long-context table) that summary.py reads
EARLIER_TEXT = """template tokens around the content: 4
1,000,000: prompt 1,000,000 tokens, cold read 93.7 s (10,668 tokens/s)
  chat 1: 1694 tokens at 96.5 tok/s, first token 0.24 s, cached 1000256
1,000,000: TG after it, chat 84.3 / code 155.0 tok/s (medians of 9)
2,050,000: prompt 2,050,000 tokens, cold read 217.0 s (9,447 tokens/s)
2,050,000: TG after it, chat 84.7 / code 152.2 tok/s (medians of 9)
4,150,000: prompt 4,150,000 tokens, cold read 535.2 s (7,754 tokens/s)
4,150,000: TG after it, chat 83.5 / code 147.2 tok/s (medians of 9)
"""

SUMMARY_JSON = [
    {"target": 1000000, "cold": {"prompt_tokens": 1000256, "completion_tokens": 256, "ttft_s": 93.7, "tg": 90.0, "cached": 0},
     "prefill_tok_s": 10668.0, "tg_chat_median": 84.3, "tg_code_median": 155.0,
     "requests": {"chat": [{"tg": 84.3}] * 8 + [{"tg": 93.3}], "code": [{"tg": 155.0}] * 8 + [{"tg": 146.0}]}},
    {"target": 2050000, "cold": {"prompt_tokens": 2050256, "completion_tokens": 256, "ttft_s": 217.0, "tg": 90.0, "cached": 12},
     "prefill_tok_s": 9447.0, "tg_chat_median": 84.7, "tg_code_median": 152.2,
     "requests": {"chat": [{"tg": 84.7}] * 9, "code": [{"tg": 152.2}] * 9}},
]


class SummaryLongctxTests(unittest.TestCase):
    """summary.py: the long-context rows come from the measured pass's longctx.json (or the older longctxtg text), nothing from warm/."""

    def table(self, files):
        t = Tree(self.addCleanup, tools=("summary.py",))
        for name, text in files.items():
            write(os.path.join(t.out, name), text)
        r = subprocess.run(["python3", os.path.join(t.tb, "summary.py"), t.out], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(os.path.dirname(t.out), "SUMMARY.md")) as f:
            return f.read()

    def test_the_rows_come_from_longctx_json(self):
        table = self.table({"longctx.json": json.dumps(SUMMARY_JSON)})
        self.assertIn("1,000,000 tokens", table)
        self.assertIn("cold read 93.7 s (10,668 tokens/s, 0 of 1,000,256 tokens cached); TG after it, chat 85.3 / code 154.0 tok/s (average of 9)", table)
        self.assertIn("2,050,000 tokens", table)
        self.assertIn("(9,447 tokens/s, 12 of 2,050,256 tokens cached)", table)

    def test_the_warm_pass_is_not_read(self):
        table = self.table({"warm/longctx.json": json.dumps(SUMMARY_JSON)})
        self.assertNotIn("long context", table)

    def test_a_run_without_the_test_has_no_rows(self):
        self.assertNotIn("long context", self.table({"c1.txt": "chat 1 user: median 86.0\n"}))

    def test_the_text_of_the_earlier_run_gives_the_rows_of_the_readme_table(self):
        table = self.table({"longctx.txt": EARLIER_TEXT})
        self.assertIn("cold read 93.7 s (10,668 tokens/s); TG after it, chat 84.3 / code 155.0 tok/s (median of 9)", table)
        self.assertIn("cold read 217.0 s (9,447 tokens/s); TG after it, chat 84.7 / code 152.2 tok/s (median of 9)", table)
        self.assertIn("cold read 535.2 s (7,754 tokens/s); TG after it, chat 83.5 / code 147.2 tok/s (median of 9)", table)


if __name__ == "__main__":
    unittest.main()
