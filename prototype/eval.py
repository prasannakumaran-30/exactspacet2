import csv
from rag_prototype import retrieve, guardrails, generate

def faithful(answer, chunks):
    # Faithful = at least one sentence of the answer shares 60%+ of its words with a retrieved chunk.
    text = " ".join(c["text"] for c in chunks).lower()
    sents = [s.strip() for s in answer.replace("\n", " ").split(".") if len(s.split()) >= 4]
    if not sents:
        return 0
    ok = 0
    for s in sents:
        words = [w for w in s.lower().split() if len(w) > 3]
        if words and sum(w in text for w in words) / len(words) >= 0.6:
            ok += 1
    return int(ok == len(sents))

rows = list(csv.DictReader(open("gold.csv", encoding="utf-8")))
with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question","expected_file","expected_page","top_file","top_page",
                "hit_at_5","page_precision_at_5","recall_at_5","mrr","top_rrf_score",
                "refused","type","answer","cited_sources","faithful"])
    for r in rows:
        exp_file = r["expected_file"].strip()
        exp_pages = [int(p) for p in r["expected_page"].replace(" ", "").split(";") if p.strip().isdigit()]
        ret = retrieve(r["question"], k=5)
        refused = guardrails(r["question"], ret) is not None
        top = ret[0] if ret else {"file": "", "page": "", "dense_score": 0}
        rel_idx = [i for i, c in enumerate(ret) if c["file"] == exp_file and int(c["page"]) in exp_pages]
        hit = int(len(rel_idx) > 0)
        precision = round(len(rel_idx) / 5, 3)
        recall = round(len({c["page"] for c in ret if c["file"] == exp_file and int(c["page"]) in exp_pages}) / len(exp_pages), 3) if exp_pages else 0
        rr = round(1.0 / (rel_idx[0] + 1), 3) if rel_idx else 0.0
        if refused:
            answer, cited, ok = "REFUSED", "", ""
        else:
            answer = generate(r["question"], ret)  # EDIT: must match your generation function name
            cited = ";".join(sorted({f'{c["file"]}:p{c["page"]}' for c in ret[:3]}))
            ok = faithful(answer, ret[:3])
        w.writerow([r["question"], exp_file, r["expected_page"], top["file"], top["page"],
                    hit, precision, recall, rr, round(top.get("dense_score", 0), 3),
                    int(refused), r.get("type", "answerable"), answer, cited, ok])
print("done")
