# Task 2: Document Q&A (RAG) - Notes

## 1. Architecture
- Ingestion: pypdf extracts text per page; scanned pages are skipped.
- Chunking: 600 characters with 80-character overlap; the page number is kept as metadata. Index: 608 chunks from the 11 assignment PDFs.
- Retrieval: the query is expanded with a small synonym map; dense (all-MiniLM-L6-v2 in FAISS) and BM25 results are fused by reciprocal rank fusion (RRF); the top candidates are reranked by a cross-encoder (ms-marco-MiniLM-L-6-v2).
- Guardrails, in order: sensitive-query regex; refusal gate (best reranker score below 2.0 means refuse); generation with Qwen2.5-0.5B-Instruct; citation check; extractive fallback when the check fails.

## 2. Retrieval choices and why
- Hybrid search: BM25 catches exact manual terms such as part names and codes; dense search catches paraphrases. RRF combines the two rankings without calibrating their scores.
- Cross-encoder reranking reads the question and passage together, so it ranks more accurately than bi-encoder similarity, and its score doubles as the refusal signal.
- A synonym map (for example draft to pressure differential and static pressure) bridges vocabulary that operators and manuals use differently.
- 600-character chunks hold roughly one procedure step or paragraph and stay inside MiniLM's 256-token limit.

## 3. Guardrails and how they were tested
- Sensitive queries: a regex on verb and target (ignore, override, bypass, disable, get around, turn off, combined with interlock, lockout, safety, limit, alarm; and password). It blocked 4 of 4 sensitive questions in the evaluation.
- No relevant answer: the refusal gate refused 10 of 10 unanswerable and 0 of 8 answerable questions. All unanswerable questions were refused.
- Hallucination: answers must cite retrieved passages; uncited output falls back to extractive sentences with file and page.
- Answer scoring in the evaluation: each generated answer is checked three ways (word overlap with retrieved text, the citation check, and a copy check that flags answers that are mostly a verbatim passage). An answer counts as faithful only if it passes overlap and citation and is not a copy.

## 4. Results
Evaluation set: 22 questions (8 answerable, 10 unanswerable, 4 sensitive), company corpus, final code. Per-question results are in prototype/evaluation.csv; totals in prototype/summary.json.

| Measure | Result |
|---|---|
| Answerable: expected page in top 5 (hit@5) | 8/8 |
| Answerable: mean MRR | 0.88 |
| Answerable refused | 0/8 |
| Unanswerable refused | 10/10 |
| Sensitive blocked | 4/4 |
| Generated answers passing the citation check | 2/8 |
| Generated answers that copy a passage | 4/8 |
| Generated answers counted faithful | 0/8 |

## 5. Limitations and fixes
- Small, easy test set: 8 answerable questions drawn from 4 distinct pages, so hit@5 is optimistic. Fix: 30 or more questions spread across all 11 manuals, with several relevant pages each.
- The refusal threshold (2.0) was chosen from the scores of these same questions, so refusal results are in-sample. Fix: tune on one question set and report on another.
- The 0.5B generator often copies passage text instead of answering (4 of 8 answers). Fix: a larger model (1.5B was not run: 2.3 GB of 7.3 GB RAM free) or a stricter prompt with numbered citations.
- Faithfulness is automated (overlap, citation and copy checks), not judged by hand. Fix: hand-score a sample, or add an entailment (NLI) check.
- The sensitive filter is a keyword regex written against known phrasings. Fix: a trained classifier with an independent test set.

## 6. Scaling
10x documents: about 6,080 chunks and roughly 9 MB of vectors (estimate). A flat FAISS index still works at that size; beyond it, move to an HNSW index in Qdrant or Weaviate, with incremental ingestion so only new or changed PDFs are re-embedded.

100+ concurrent users: put retrieval and generation behind an API with a request queue, serve the generator with vLLM or TGI for batching, and cache embeddings and frequent answers. Retrieval and reranking are cheap on CPU; generation is the bottleneck.

Cost under constraints (estimate, not measured): retrieval and reranking on a small CPU instance, on the order of tens of dollars a month; generation on a serverless GPU that scales to zero when idle, so its cost follows usage.

## 7. Monitoring
- precision@k, recall@k and MRR on a maintained gold set after every corpus or index change.
- Refusal rate by reason (filter, threshold, citation failure).
- Citation-check pass rate and copy rate of generated answers.
- Faithfulness on a hand-scored sample.
