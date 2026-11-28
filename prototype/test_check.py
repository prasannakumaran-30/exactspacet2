from rag_prototype import citation_check

ret = [{"file": "A.pdf", "page": 1, "text": "The cyclone removes dust from gas using centrifugal force."}]

cases = {
    "supported, cited": ("The cyclone removes dust from gas [A.pdf p.1].", "kept"),
    "uncited": ("The cyclone removes dust from gas.", "CITATION_FAIL"),
    "wrong page": ("The cyclone removes dust from gas [A.pdf p.9].", "CITATION_FAIL"),
    "cited but unrelated": ("Pumps lubricate the bearings weekly [A.pdf p.1].", "CITATION_FAIL"),
}
for name, (text, expect) in cases.items():
    out = citation_check(text, ret)
    ok = (out != "CITATION_FAIL") if expect == "kept" else (out == expect)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {out}")