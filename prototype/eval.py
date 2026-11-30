import csv, re, difflib
from rag_prototype import retrieve, guardrails, generate, citation_check, extractive_answer

def copied_from_passage(answer, chunks):
    # 1 if 60% or more of the answer is one unbroken run of text from a retrieved passage.
    a = re.sub(r"\[\d+\]", "", answer).strip()
    if len(a) < 40:
        return 0
    best = 0
    for c in chunks:
        m = difflib.SequenceMatcher(None, a, c["text"], autojunk=False).find_longest_match(0, len(a), 0, len(c["text"]))
        best = max(best, m.size)
    return int(best / len(a) >= 0.6)

rows = list(csv.DictReader(open("gold.csv", encoding="utf-8")))
with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question", "type", "expected_file", "expected_page", "top_file", "top_page",
                "hit_at_5", "page_precision_at_5", "recall_at_5", "mrr", "top_rrf_score", "refused",
                "raw_answer", "citation_check_pass", "copied_from_passage",
                "final_answer", "answer_source", "final_cites_expected_page", "retrieved_top5"])
    for r in rows:
        exp_file = r["expected_file"].strip()
        exp_pages = [int(p) for p in r["expected_page"].replace(" ", "").split(";") if p.strip().isdigit()]
        ret = retrieve(r["question"], k=5)
        refusal = guardrails(r["question"], ret)
        top = ret[0] if ret else {"file": "", "page": "", "dense_score": 0}
        rel_idx = [i for i, c in enumerate(ret) if c["file"] == exp_file and int(c["page"]) in exp_pages]
        hit = int(len(rel_idx) > 0)
        precision = round(len(rel_idx) / 5, 3)
        recall = round(len({c["page"] for c in ret if c["file"] == exp_file and int(c["page"]) in exp_pages}) / len(exp_pages), 3) if exp_pages else 0
        rr = round(1.0 / (rel_idx[0] + 1), 3) if rel_idx else 0.0
        retrieved = ";".join(f'{c["file"]}:p{c["page"]}' for c in ret)
        if refusal:
            raw, cite_ok, copied, final, source, cites_exp = "", "", "", refusal, "refused", ""
        else:
            # final = what rag_prototype.py --ask shows the user
            raw = generate(r["question"], ret)
            checked = citation_check(raw, ret)
            cite_ok = int(checked not in ("CITATION_FAIL", "NOT_FOUND"))
            copied = copied_from_passage(raw, ret)
            if cite_ok:
                final, source = checked, "generated"
            else:
                final, source = extractive_answer(r["question"], ret), "extractive"
            cites_exp = int(any(f"[{exp_file} p.{p}]" in final for p in exp_pages)) if exp_pages else ""
        w.writerow([r["question"], r["type"], exp_file, r["expected_page"], top["file"], top["page"],
                    hit, precision, recall, rr, round(top.get("dense_score", 0), 3), int(bool(refusal)),
                    raw, cite_ok, copied, final, source, cites_exp, retrieved])
print("done")
