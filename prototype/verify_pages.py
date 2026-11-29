import csv, re
from pathlib import Path
from pypdf import PdfReader

def norm(t):
    return re.sub(r"\s+", " ", t or "").lower()

pages = {}
for pdf in sorted(Path("docs").glob("*.pdf")):
    for i, pg in enumerate(PdfReader(str(pdf)).pages, 1):
        pages[(pdf.name, i)] = norm(pg.extract_text())

KW = {
    "What are disadvantages of a separator vs cyclone?": ["stacks up", "short-circuit", "underflow"],
    "What is a cyclone separator?": ["modified standard cyclone", "cyclone separator"],
    "How to clean a cyclone?": ["clean", "wire brush", "rust inhibitor"],
    "What is dust collector C series?": ["dust collector", "c series", "dust-hog", "dusthog"],
    "What are SOP steps for cyclone?": ["sop", "step", "procedure"],
    "What is emission control?": ["emission"],
    "How to handle high inlet temp?": ["inlet temp", "high temperature", "temperature"],
    "What is maintenance for cyclone?": ["maintenance", "inspect"],
    "What is emission control maintenance?": ["emission", "maintenance"],
    "What is dust collector maintenance?": ["maintenance", "clean"],
    "What is separator advantage?": ["advantage"],
    "What is cyclone general description?": ["description", "cyclone"],
}

gold = list(csv.DictReader(open("gold.csv", encoding="utf-8")))
for r in gold:
    if r["type"] != "answerable":
        continue
    q, f, p = r["question"], r["expected_file"], int(r["expected_page"])
    print("\n" + "=" * 70)
    print(f"Q: {q}\nexpected: {f} p.{p}")
    text = pages.get((f, p), "")
    print("expected page starts:", (text[:300] or "NO TEXT (scanned or missing page)"))
    if q not in KW:
        print("  NO KEYWORDS DEFINED")
        continue
    for k in KW[q]:
        on_page = k in text
        others = [f"{ff} p.{pp}" for (ff, pp), t in pages.items() if k in t and (ff, pp) != (f, p)]
        print(f"  '{k}': on expected page={on_page}; other pages={len(others)} {others[:4]}")