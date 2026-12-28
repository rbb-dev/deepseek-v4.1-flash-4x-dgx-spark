import re, sys
src = open("golden/doc_tokens.py").read()
exec(src.split("from transformers")[0], {"__name__": "__main__"})
src = open("golden/doc_tokens.py").read()
for n in (0, 1, 2):
    sys.argv = ["golden/doc_tokens.py"] + ["x"] * n
    try:
        exec(compile(src, "golden/doc_tokens.py", "exec"), {"__name__": "__main__"})
    except SystemExit as e:
        print(n, "exit", e.code, flush=True)
    except Exception as e:
        print(n, type(e).__name__, e, flush=True)
