import csv, json, re, difflib
import rag_prototype as rp
from collections import defaultdict

rows = list(csv.DictReader(open("evaluation.csv", encoding="utf-8-sig")))
cols = list(rows[0].keys())
ans_col = next((c for c in cols if c.lower() in ("answer", "model_answer", "generated_answer")), None) \
    or next((c for c in cols if "answer" in c.lower() and "answerable" not in c.lower()), None)
faith_col = next((c for c in cols if "faith" in c.lower()), None)
src_col = next((c for c in cols if c.lower() == "cited_sources"), None)
print("answer column:", ans_col, "| faithful column:", faith_col, "| sources column:", src_col)
YES = ("1", "1.0", "True", "true")

def cite_ok(answer, ret):
    try: out = rp.citation_check(answer, ret)
    except TypeError: out = rp.citation_check(answer)
    s = str(out).strip().upper()
    return 0 if (not s or s.startswith("CITATION_FAIL") or s.startswith("NOT_FOUND")) else 1

def copied(answer, ret):
    a = re.sub(r"\[\d+\]", "", answer).strip()
    if len(a) < 40: return 0
    best = 0
    for c in ret:
        m = difflib.SequenceMatcher(None, a, c["text"], autojunk=False).find_longest_match(0, len(a), 0, len(c["text"]))
        best = max(best, m.size)
    return int(best / len(a) >= 0.6)

for r in rows:
    a = (r.get(ans_col) or "").strip() if ans_col else ""
    r["word_overlap_pass"] = r.get(faith_col, "") if faith_col else ""
    if faith_col and faith_col != "faithful": r.pop(faith_col, None)
    if a and str(r.get("refused", "")) not in YES:
        ret = rp.retrieve(r["question"], k=5)
        r["citation_check_pass"] = cite_ok(a, ret)
        r["copied_from_passage"] = copied(a, ret)
        r["faithful"] = int(str(r["word_overlap_pass"]) in YES and r["citation_check_pass"] == 1 and r["copied_from_passage"] == 0)
    else:
        r["citation_check_pass"] = ""; r["copied_from_passage"] = ""; r["faithful"] = ""
    if src_col: r["retrieved_top3"] = r.pop(src_col)

with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

g = defaultdict(list)
for r in rows: g[r["type"]].append(r)
def cnt(t, k): return sum(1 for r in g[t] if str(r.get(k, "")) in YES)
A = g["answerable"]
answered = [r for r in A if r["faithful"] != ""]
mrr = [float(r["mrr"]) for r in A if str(r.get("mrr", "")).strip() not in ("",)]
S = dict(
    n_total=len(rows), chunks=len(json.load(open("index/chunks.json", encoding="utf-8"))),
    n_ans=len(A), hit_ans=cnt("answerable", "hit_at_5"), ref_ans=cnt("answerable", "refused"),
    n_un=len(g["unanswerable"]), ref_un=cnt("unanswerable", "refused"),
    n_sens=len(g["sensitive"]), ref_sens=cnt("sensitive", "refused"),
    n_answered=len(answered), faithful=sum(1 for r in answered if r["faithful"] == 1),
    copied=sum(1 for r in answered if r["copied_from_passage"] == 1),
    cite_pass=sum(1 for r in answered if r["citation_check_pass"] == 1),
    distinct_pages=len({(r["expected_file"], r["expected_page"]) for r in A}),
    mrr_mean=round(sum(mrr) / len(mrr), 2) if mrr else None,
    unanswered_not_refused=[r["question"] for r in g["unanswerable"] if str(r.get("refused", "")) not in YES],
)
json.dump(S, open("summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))
