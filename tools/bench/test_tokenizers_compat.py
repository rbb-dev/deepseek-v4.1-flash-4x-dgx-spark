"""Host tests of the repo's Python tools against `tokenizers` 0.x and 1.x. No engine, no Spark, no model: a tiny byte-level BPE
tokenizer.json is built here.

tokenizers 1.0 split the class in two: `Tokenizer` is the editable spec (it has no encode, decode, token_to_id or get_vocab) and
`Tokenizer.compile()` returns the CompiledTokenizer that has them; 1.0's Encoding has no `offsets`. The tools make the calls of 0.x:

- every tool that loads a tokenizer.json compiles it where the class has no `encode` (a check of the source, so a new tool cannot forget);
- the calls the tools make (encode with add_special_tokens, encode_batch, decode, token_to_id, id_to_token, get_vocab, get_vocab_size)
  give the same ids and strings on 0.23.3 and on 1.0.0 (the expected values below were read on 0.23.3 and checked on 1.0.0), special
  tokens in the text included;
- longctx_tg.py cuts its document where 0.x's offsets put the n-th token's end, and runs end to end against a fake server;
- needles_boundary.py's Tok class encodes and decodes.

    python3 -m unittest test_tokenizers_compat -v        or        python3 test_tokenizers_compat.py        (in tools/bench/)

Run it under each version you support (`python3 -m venv v; v/bin/pip install tokenizers==1.0.0`): it is the version that decides.
"""
import ast
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

try:
    import tokenizers
    from tokenizers import Tokenizer
except ImportError:
    tokenizers = Tokenizer = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NEEDLES = os.path.join(ROOT, "ds41f-4xgx10-switchless", "engine", "server", "tests", "needles_boundary.py")

# the one statement every tool puts after it loads a tokenizer (N = the name it was loaded into)
COMPILE = '{n} = {n} if hasattr({n}, "encode") else {n}.compile()'

TEXT = "the cat saw the café 日本語 end"
# the character offset where each token of TEXT ends, 0.23.3's Encoding.offsets (1.0 has none): a character of several bytes
# is several tokens that all end where the character ends. Keep these lists: they are what a 1.x that brings offsets back, in other
# units, has to meet (text_through takes the offsets whenever the encoding has them).
OFFSETS_END = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 20, 21, 22, 22, 22, 23, 23, 23, 24, 24, 24, 25, 26, 27, 28]
IDS = [116, 256, 32, 99, 97, 116, 32, 115, 97, 119, 258, 32, 99, 97, 102, 195, 169, 32, 230, 151, 165, 230, 156, 172, 232, 170, 158,
       32, 101, 110, 100]
BOS, EOS, TAG = 259, 260, 261  # the added tokens: two special, one plain

# more texts for the cut, with the offsets' ends read on 0.23.3 (1.0.0 gives the same ids): a literal U+FFFD (a character cut in the
# middle decodes to U+FFFD too), a 4-byte character, special and plain added tokens spelled in the text
FFFD_ENDS = {
    "x\ufffd\U0001F600y\ufffd": [1, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5, 5],
    "\ufffd\ufffd": [1, 1, 1, 2, 2, 2],
    "a\ufffd\u2028b": [1, 2, 2, 2, 3, 3, 3, 4],
}
SPECIAL_TEXT = "a<|bos|>the<|eos|>b<tag>c \u00e9"
SPECIAL_IDS = [97, BOS, 116, 256, EOS, 98, TAG, 99, 32, 195, 169]
SPECIAL_ENDS = [1, 8, 9, 11, 18, 19, 24, 25, 26, 27, 27]
# the same through the pipeline of DeepSeek's tokenizer.json (real_shape_spec): ids and the offsets' ends
REAL_SHAPE = {
    "12345 a7.5% \u00e9 \u65e5\u672c\u8a9e \U0001F600\r\n x\ufffd\n": (
        [49, 50, 51, 52, 53, 32, 97, 55, 46, 53, 37, 32, 195, 169, 32, 230, 151, 165, 230, 156, 172, 232, 170, 158, 32, 240, 159, 152, 128,
         13, 10, 32, 120, 239, 191, 189, 10],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 19, 19, 19, 19, 20, 21, 22, 23, 24,
         24, 24, 25]),
    "the 12the 3he\u65e5he x": (
        [116, 256, 32, 49, 50, 116, 256, 32, 51, 256, 230, 151, 165, 256, 32, 120],
        [1, 3, 4, 5, 6, 7, 9, 10, 11, 13, 14, 14, 14, 16, 17, 18]),
}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tiny_spec():
    """A byte-level BPE (ids 0-255 the bytes, 256-258 three merges) with two special added tokens, one plain, and a post-processor that
    puts <|bos|> in front when add_special_tokens is true; written as tokenizer.json text so it loads the same on 0.x and 1.x."""
    b2u = bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    vocab.update({"he": 256, "Ġt": 257, "Ġthe": 258})

    def added(i, content, special=True):
        return {"id": i, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
                "special": special}

    seq = {"Sequence": {"id": "A", "type_id": 0}}
    bos = {"SpecialToken": {"id": "<|bos|>", "type_id": 0}}
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [added(BOS, "<|bos|>"), added(EOS, "<|eos|>"), added(TAG, "<tag>", False)],
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": {"type": "TemplateProcessing", "single": [bos, seq],
                               "pair": [bos, seq, {"Sequence": {"id": "B", "type_id": 1}}],
                               "special_tokens": {"<|bos|>": {"id": "<|bos|>", "ids": [BOS], "tokens": ["<|bos|>"]}}},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": vocab, "merges": ["h e", "Ġ t", "Ġt he"]}}


def real_shape_spec():
    """tiny_spec() with the pre-tokenizer, post-processor and decoder of DeepSeek's tokenizer.json (three Split patterns, then ByteLevel
    without its regex; ByteLevel post-processor, trim_offsets false), so the suite sees what the real file's pipeline does on 1.x."""
    spec = tiny_spec()
    split = lambda regex: {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False}
    spec["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
        split("\\p{N}{1,3}"), split("[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"),
        split("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"),
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
    spec["post_processor"] = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}
    return spec


def compiled(tok):
    """What the tools do after Tokenizer.from_file / from_str: COMPILE, run as the tools' own text."""
    scope = {"tk": tok}
    exec(COMPILE.format(n="tk"), scope)
    return scope["tk"]


def calls(tk):
    """The calls the tools make, as plain values."""
    return {
        "ids": tk.encode(TEXT, add_special_tokens=False).ids,
        "ids_with_special": tk.encode(TEXT, add_special_tokens=True).ids,
        "special_spelled_in_the_text": tk.encode("a<|bos|>the<|eos|><tag>b", add_special_tokens=False).ids,
        "batch": [e.ids for e in tk.encode_batch(["the", "he the", ""], add_special_tokens=False)],
        "decode": tk.decode(tk.encode(TEXT, add_special_tokens=False).ids, skip_special_tokens=False),
        "decode_skips_special": tk.decode(tk.encode("a<|bos|>b<tag>", add_special_tokens=False).ids),
        "decode_one": [tk.decode([i]) for i in IDS[:4]],
        "token_to_id": [tk.token_to_id("<|bos|>"), tk.token_to_id("Ġthe"), tk.token_to_id("nope")],
        "id_to_token": [tk.id_to_token(BOS), tk.id_to_token(0), tk.id_to_token(9999)],
        "vocab_size": [tk.get_vocab_size(with_added_tokens=False), tk.get_vocab_size(with_added_tokens=True)],
        "vocab_len": len(tk.get_vocab(with_added_tokens=False)),
    }


EXPECTED = {
    "ids": IDS,
    "ids_with_special": [BOS] + IDS,
    "special_spelled_in_the_text": [97, BOS, 116, 256, EOS, TAG, 98],
    "batch": [[116, 256], [256, 258], []],
    "decode": TEXT,
    "decode_skips_special": "ab<tag>",
    "decode_one": ["t", "he", " ", "c"],
    "token_to_id": [BOS, 258, None],
    "id_to_token": ["<|bos|>", "Ā", None],
    "vocab_size": [259, 262],
    "vocab_len": 259,
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tool_sources():
    """Every Python file of the repo that imports Tokenizer, but DeepSeek's own copy under ref/inference and the vendored crates."""
    skip = {".git", "vendor", "readme-run", "node_modules", "target"}
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip and not (d == "inference" and os.path.basename(dirpath) == "ref")]
        for f in files:
            if f.endswith(".py") and f != os.path.basename(__file__):
                path = os.path.join(dirpath, f)
                with open(path, encoding="utf-8") as fh:
                    if "from tokenizers import" in fh.read():
                        yield path


def loads_of(path):
    """(the assignment, the statement after it) for each `X = Tokenizer.from_file(...)` / `X = Tokenizer.from_str(...)` in the file."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    found = []
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for i, st in enumerate(body):
            call = st.value if isinstance(st, ast.Assign) else None
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in ("from_file", "from_str")
                    and isinstance(call.func.value, ast.Name) and call.func.value.id == "Tokenizer"):
                found.append((st, body[i + 1] if i + 1 < len(body) else None))
    return found


@unittest.skipUnless(tokenizers, "needs the Python package tokenizers")
class EveryToolCompilesTests(unittest.TestCase):
    """A check of the source: Tokenizer.from_file / from_str is followed by COMPILE in every tool."""

    def test_the_tools_were_found(self):
        names = {os.path.relpath(p, ROOT) for p in tool_sources()}
        for want in ("tools/bench/longctx_bench.py",
                     "ds41f-4xgx10-switchless/engine/server/tests/needles_boundary.py",
                     "altar1-4xgx10-switchless/ref/make_tokens.py"):
            self.assertIn(want, names)
        self.assertGreaterEqual(len(names), 10, sorted(names))

    def test_each_load_is_followed_by_the_compile_line(self):
        wrong = []
        for path in tool_sources():
            rel = os.path.relpath(path, ROOT)
            loads = loads_of(path)
            if not loads:
                wrong.append(rel + ": imports Tokenizer but has no `X = Tokenizer.from_file(...)` / `from_str(...)` statement")
            for st, after in loads:
                target = ast.unparse(st.targets[0])
                want = COMPILE.format(n=target)
                if after is None or ast.dump(after) != ast.dump(ast.parse(want).body[0]):
                    wrong.append("%s:%d: right after it, `%s`" % (rel, st.lineno, want))
        self.assertEqual(wrong, [], "tokenizers 1.0: compile what is loaded")

    def test_no_tool_reads_offsets_but_text_through(self):
        # tokenizers 1.0's Encoding has no offsets
        for name, count in (("longctx_tg.py", 0), ("longctx_bench.py", 1)):
            with open(os.path.join(HERE, name), encoding="utf-8") as f:
                self.assertEqual(f.read().count(".offsets"), count, name)


@unittest.skipUnless(tokenizers, "needs the Python package tokenizers")
class CallsTests(unittest.TestCase):
    """The calls the tools make, on the tiny tokenizer, after COMPILE; the values are the same on 0.23.3 and on 1.0.0."""

    def setUp(self):
        self.tk = compiled(Tokenizer.from_str(json.dumps(tiny_spec())))

    def test_the_calls_give_the_ids_and_strings_of_0_23_3(self):
        got = calls(self.tk)
        for key, want in EXPECTED.items():
            self.assertEqual(got[key], want, key)

    def test_the_spec_variants_the_tools_load(self):
        # check_against_sglang.py loads the spec with its added tokens emptied; gen_tokenizer_cases.py with ignore_merges set
        def encode(spec_change, text, special):
            spec = tiny_spec()
            spec_change(spec)
            return compiled(Tokenizer.from_str(json.dumps(spec))).encode(text, add_special_tokens=special).ids
        emptied = encode(lambda s: s.update(added_tokens=[]), "a<|bos|>the", False)
        self.assertEqual(emptied, [97, 60, 124, 98, 111, 115, 124, 62, 116, 256])  # the spelling, as plain text
        self.assertEqual(encode(lambda s: s["model"].update(ignore_merges=True), "a<|bos|>the", False), [97, BOS, 116, 256])
        self.assertEqual(encode(lambda s: s["model"].update(ignore_merges=True), "he", True), [BOS, 256])

    def test_a_0_x_tokenizer_is_used_as_it_is(self):
        raw = Tokenizer.from_str(json.dumps(tiny_spec()))
        if hasattr(raw, "encode"):
            self.assertIs(compiled(raw), raw)

    def test_the_tokenizer_loaded_from_a_file_is_the_one_from_a_string(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        path = os.path.join(d, "tokenizer.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(tiny_spec(), f, ensure_ascii=False)
        self.assertEqual(calls(compiled(Tokenizer.from_file(path))), calls(self.tk))


@unittest.skipUnless(tokenizers, "needs the Python package tokenizers")
class LongctxBenchTests(unittest.TestCase):
    """longctx_bench.py's load_tokenizer and text_through, which longctx_tg.py imports."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        cls.path = os.path.join(cls.dir, "tokenizer.json")
        with open(cls.path, "w", encoding="utf-8") as f:
            json.dump(tiny_spec(), f, ensure_ascii=False)
        cls.bench = load_module("longctx_bench_under_test", os.path.join(HERE, "longctx_bench.py"))

    def test_load_tokenizer_has_the_calls(self):
        got = calls(self.bench.load_tokenizer(self.path))
        for key, want in EXPECTED.items():
            self.assertEqual(got[key], want, key)

    def test_the_text_through_each_token_ends_where_0_x_offsets_end_it(self):
        tok = self.bench.load_tokenizer(self.path)
        enc = tok.encode(TEXT, add_special_tokens=False)
        self.assertEqual(len(enc.ids), len(OFFSETS_END))
        for n in range(1, len(OFFSETS_END) + 1):
            cut = self.bench.text_through(tok, TEXT, enc, n)
            self.assertEqual(len(cut), OFFSETS_END[n - 1], "token %d: %r" % (n, cut))
            self.assertTrue(TEXT.startswith(cut), "token %d: %r" % (n, cut))


    def cuts_are_the_offsets(self, tok, text, ends):
        enc = tok.encode(text, add_special_tokens=False)
        self.assertEqual(len(enc.ids), len(ends), repr(text))
        for n in range(1, len(ends) + 1):
            cut = self.bench.text_through(tok, text, enc, n)
            self.assertEqual(len(cut), ends[n - 1], "%r token %d: %r" % (text, n, cut))
            self.assertTrue(text.startswith(cut), "%r token %d: %r" % (text, n, cut))

    def tokenizer(self, spec):
        path = os.path.join(self.dir, "t%d.json" % id(spec))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False)
        return self.bench.load_tokenizer(path)

    def test_a_literal_u_fffd_next_to_the_cut_is_the_documents_own(self):
        # a cut character decodes to one U+FFFD; the document's own are not taken for it (the first rule took all of them)
        tok = self.tokenizer(tiny_spec())
        for text, ends in FFFD_ENDS.items():
            self.cuts_are_the_offsets(tok, text, ends)

    def test_special_tokens_spelled_in_the_text_are_cut_with_it(self):
        tok = self.tokenizer(tiny_spec())
        self.assertEqual(tok.encode(SPECIAL_TEXT, add_special_tokens=False).ids, SPECIAL_IDS)
        self.cuts_are_the_offsets(tok, SPECIAL_TEXT, SPECIAL_ENDS)  # decode must not skip them

    def test_the_pipeline_of_the_real_tokenizer_ids_and_cuts(self):
        tok = self.tokenizer(real_shape_spec())
        for text, (ids, ends) in REAL_SHAPE.items():
            self.assertEqual(tok.encode(text, add_special_tokens=False).ids, ids, repr(text))
            self.cuts_are_the_offsets(tok, text, ends)

    def test_a_decode_that_does_not_give_back_the_text_is_refused_where_the_cut_needs_it(self):
        spec = tiny_spec()
        spec["normalizer"] = {"type": "Replace", "pattern": {"String": "e"}, "content": "E"}  # decode gives "thE", not "the"
        tok = self.tokenizer(spec)
        enc = tok.encode("the cat", add_special_tokens=False)
        n = len(enc.ids)
        if hasattr(enc, "offsets"):  # 0.x cuts by the offsets and never decodes
            self.assertEqual(self.bench.text_through(tok, "the cat", enc, n), "the cat")
        else:
            with self.assertRaises(SystemExit) as refused:
                self.bench.text_through(tok, "the cat", enc, n)
            self.assertIn("does not give back the text", str(refused.exception))


@unittest.skipUnless(tokenizers, "needs the Python package tokenizers")
class NeedlesBoundaryTests(unittest.TestCase):
    """needles_boundary.py's Tok (its engine client is not needed: serve_test is stood in for)."""

    def test_tok_encodes_and_decodes(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        path = os.path.join(d, "tokenizer.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(tiny_spec(), f, ensure_ascii=False)
        sys.modules["serve_test"] = types.SimpleNamespace(Engine=None, load_npy_i32=None, show=None)
        self.addCleanup(sys.modules.pop, "serve_test", None)
        tok = load_module("needles_boundary_under_test", NEEDLES).Tok(path)
        self.assertEqual(tok.enc(TEXT), IDS)
        self.assertEqual(tok.dec(IDS), TEXT)
        self.assertEqual(tok.enc("a<|bos|>b"), [97, BOS, 98])  # a special token spelled in the text is its id


@unittest.skipUnless(tokenizers, "needs the Python package tokenizers")
@unittest.skipUnless(glob.glob("/usr/lib/python3*/**/*.py", recursive=True), "longctx_tg.py cuts its documents from the host's Python files")
class LongctxTgEndToEndTests(unittest.TestCase):
    """The real longctx_tg.py with the real tokenizers package against the fake server of test_readme_bench.py."""

    TARGET = 20000

    def test_the_prompt_has_the_asked_size_in_the_tokenizers_count(self):
        from test_readme_bench import FakeServer
        server = FakeServer()
        self.addCleanup(server.stop)
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        tj = os.path.join(d, "tokenizer.json")
        with open(tj, "w", encoding="utf-8") as f:
            json.dump(tiny_spec(), f, ensure_ascii=False)
        key = os.path.join(d, "key")
        with open(key, "w") as f:
            f.write("k\n")
        os.makedirs(os.path.join(d, "py"))
        with open(os.path.join(d, "py", "sitecustomize.py"), "w") as f:  # the tool sleeps 10 s between sizes
            f.write("import time\ntime.sleep = lambda s: None\n")
        out = os.path.join(d, "out.json")
        env = dict(os.environ, PYTHONPATH=os.path.join(d, "py"), no_proxy="127.0.0.1,localhost", NO_PROXY="127.0.0.1,localhost")
        for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "BENCH_SEED"):
            env.pop(k, None)  # a proxy would carry the test's localhost requests away
        r = subprocess.run([sys.executable, os.path.join(HERE, "longctx_tg.py"), "--url", server.url, "--key-file", key, "--model", "m",
                            "--tokenizer", tj, "--tokens", str(self.TARGET), "--runs", "1", "--out", out],
                           env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        cold = [x for x in server.log if x["max_tokens"] == 256 and x["messages"] == 1]
        self.assertEqual(len(cold), 1)
        tk = compiled(Tokenizer.from_file(tj))
        probe_tokens = len(tk.encode("Reply with one word: ok", add_special_tokens=False).ids)
        overhead = (-(-len("Reply with one word: ok") // 4) + 4) - probe_tokens  # the fake server's count less the tokenizer's
        got = len(tk.encode(cold[0]["first"], add_special_tokens=False).ids)
        self.assertAlmostEqual(got, self.TARGET - overhead, delta=8)  # joins of the pieces cost a few tokens
        with open(out) as f:
            self.assertEqual(json.load(f)[0]["target"], self.TARGET)


if __name__ == "__main__":
    unittest.main()
