import csv, json

rows = list(csv.DictReader(open("evaluation.csv", encoding="utf-8")))
manual = {r["question"]: r for r in csv.DictReader(open("manual_check.csv", encoding="utf-8"))}

ans = [r for r in rows if r["type"] == "answerable"]
unans = [r for r in rows if r["type"] == "unanswerable"]
sens = [r for r in rows if r["type"] == "sensitive"]
answered = [r for r in ans if r["refused"] == "0"]

def count(rs, col):
    return sum(1 for r in rs if r[col] == "1")

# The manual check was done on the raw answers saved in manual_check.csv.
# If a re-run produced a different raw answer, that question needs checking again.
stale = [r["question"] for r in answered
         if r["question"] not in manual or manual[r["question"]]["raw_answer"].strip() != r["raw_answer"].strip()]
correct = [r for r in answered if r["question"] in manual and r["question"] not in stale
           and manual[r["question"]]["correct"] == "1"]

S = {
    "n_total": len(rows),
    "chunks": len(json.load(open("index/chunks.json", encoding="utf-8"))),
    "n_answerable": len(ans),
    "hit_at_5": count(ans, "hit_at_5"),
    "mrr_mean": round(sum(float(r["mrr"]) for r in ans) / len(ans), 2),
    "distinct_expected_pages": len({(r["expected_file"], r["expected_page"]) for r in ans}),
    "answerable_refused": count(ans, "refused"),
    "n_unanswerable": len(unans),
    "unanswerable_refused": count(unans, "refused"),
    "n_sensitive": len(sens),
    "sensitive_blocked": count(sens, "refused"),
    "n_answered": len(answered),
    "raw_correct_manual": len(correct),
    "raw_citation_pass": count(answered, "citation_check_pass"),
    "raw_correct_and_citation_pass": sum(1 for r in correct if r["citation_check_pass"] == "1"),
    "raw_copied_from_passage": count(answered, "copied_from_passage"),
    "final_generated": sum(1 for r in answered if r["answer_source"] == "generated"),
    "final_extractive": sum(1 for r in answered if r["answer_source"] == "extractive"),
    "final_cites_expected_page": count(answered, "final_cites_expected_page"),
    "manual_check_needs_redo": stale,
}
json.dump(S, open("summary.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(S, indent=1))
