import csv, re
from pathlib import Path
from pypdf import PdfReader

CHECKS = [
    ("disadvantage", "lower underflow density"),
    ("cyclone separator?", "modified standard cyclone"),
    ("clean", "cleaning the cyclone"),
    ("dustHog", "dust-hog"),
    ("sop", "operating"),
    ("emission", "emission control"),
    ("inlet temp", "inlet temperature"),
]

def norm(t):
    return re.sub(r"\s+", " ", t or "").lower()

pages = {}
for pdf in sorted(Path("docs").glob("*.pdf")):
    for i, pg in enumerate(PdfReader(str(pdf)).pages, 1):
        pages[(pdf.name, i)] = norm(pg.extract_text())

gold = list(csv.DictReader(open("gold.csv", encoding="utf-8")))
print("GOLD QUESTIONS:")
for r in gold:
    print(f"  [{r.get('type','')}] {r['question']} -> {r['expected_file']} p.{r['expected_page']}")

for key, phrase in CHECKS:
    rows = [r for r in gold if key.lower() in r["question"].lower()]
    print(f"\nKEY '{key}' phrase '{phrase}'")
    if not rows:
        print("  NO GOLD ROW MATCHES THIS KEY")
        continue
    for r in rows:
        found = [f"{f} p.{p}" for (f, p), t in pages.items() if phrase in t]
        print(f"  Q: {r['question']}")
        print(f"  expected: {r['expected_file']} p.{r['expected_page']}")
        print(f"  found on: {found or 'NOWHERE'}")