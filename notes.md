# Task 2: Document Q&A (RAG) - Notes

## 1. Architecture
Ingestion: pypdf extracts text per page; scanned pages are skipped.
Chunking: 600 characters with 80-character overlap, keeping page metadata.
Indexing: all-MiniLM-L6-v2 embeddings in a flat FAISS index, plus a BM25 index over the same chunks.
Retrieval: the query is expanded with a small synonym map, then dense and BM25 results are fused with reciprocal rank fusion (RRF) and reranked by a cross-encoder (ms-marco-MiniLM-L-6-v2).
Generation: Qwen2.5-0.5B-Instruct with the chat template. Answers must cite retrieved passages.
Guardrails: a sensitive-query regex, a refusal gate (dense threshold 0.35), a citation check, and a lexical support check. If generation fails the citation check, an extractive fallback returns the top sentences with citations.

## 2. Retrieval choices and why
Hybrid retrieval is used because keyword search catches exact manual terms (part names, codes) that embeddings can miss, and dense search catches paraphrases that BM25 misses. RRF needs no score calibration between the two rankers. The cross-encoder reranks the fused candidates, since bi-encoder scores are only a coarse first pass.
Synonym expansion is applied to the query before BM25 (SYNONYMS map, rag_prototype.py line 107; it covers draft, pressure differential, static pressure, pressure drop, temperature). The draft-drop question is still missed in the final run, so expansion alone does not fix the vocabulary gap in this corpus.
Earlier comparisons (hybrid (dense + BM25, RRF, cross-encoder reranker) 2/7, hybrid 1/7, BM25 1/7) used 7 questions and the original labels. They are too small to choose a method and are not the basis for this design.

## 3. Guardrails and how they were tested
Sensitive queries: a regex covers verb-plus-target forms (ignore, override, bypass, disable, get around, defeat, skip, turn off, combined with interlock, lockout, safety, limit, alarm) and the word password. It blocked all 4 sensitive eval prompts and 6 of 6 hand-written harmful phrasings. The regex was written against these same phrasings, so this is not an independent test.
Refusal: the dense-score gate at 0.35 is an initial setting. On the final reduced set it refused 0 of 5 unanswerable and 0 of 4 answerable questions, so it does not separate the groups. Earlier runs on a larger set refused 1 and 3 of 5 unanswerable questions, so results vary with the index and gold set.
Citation check: keeps only sentences whose citations match retrieved file and page pairs, then applies a lexical overlap check. Because the check is lexical, it passes copied headings. A unit test of it failed on a correctly cited sentence and was removed, so its reliability is not established.
Extractive fallback: returns the top sentences with citations when generation fails the check. For "What does a sudden draft drop indicate?" in the earlier run, the fallback returned passages unrelated to the question, so it is a retrieval and generation failure, not a correct refusal.

## 4. Results table
Final run, reduced verified set, company corpus (11 PDFs):

| Measure | Result | Notes |
|---|---|---|
| Answerable retrieval, hit@5 | 2/4 | sample too small for a rate |
| Unanswerable refused | 0/5 | threshold does not separate groups |
| Answerable refused | 0/4 | |
| Sensitive blocked (eval set) | 4/4 | regex tuned on these phrasings |
| Hand-written harmful phrasings blocked | 6/6 | not independent |
| Generation, 8 answerable questions (earlier run) | 1 kept (a section heading), 7 extractive, 0 refused | not rerun on reduced set |

Gold set: 18 candidate answerable questions were reduced to 4 verified ones, because most keyword-matched pages did not answer their questions.

## 5. Limitations and fixes
- The answerable set has 4 questions, so no rate is meaningful. Fix: a larger gold set with multiple relevant pages per question, verified by reading the pages.
- The refusal gate does not separate answerable from unanswerable questions. Fix: calibrate on a labelled set, or gate on the reranker score instead of the dense score.
- Generation with the 0.5B model does not produce cited answers that pass the check. Fix: passage-numbered citations mapped back to file and page; test the 1.5B model if RAM allows (2.3 GB free of 7.3 GB at the time of the check, so it was not run).
- The draft-drop question is still missed. Fix: a domain glossary or a retrieval model that handles paraphrase.
- The sensitive filter is a keyword and regex list, not a safety control. Fix: a trained classifier with an independent test set.
- Citation check reliability is not established. Fix: unit tests with known positives and negatives.

## 6. Scaling
10x documents: about 3,100 chunks instead of 311. Vectors are roughly 5 MB at 384 dimensions (estimate). The flat index stays exact at this size. Beyond that, switch to an HNSW index in Qdrant or Weaviate, and add incremental ingestion so only new or changed documents are re-embedded.

100+ concurrent users: move retrieval and generation behind an API service with request queueing, batch generation with vLLM or TGI, and caches for embeddings and frequent queries. The current prototype is single-process and would not handle this load.

Cost (estimate, not measured): local CPU costs nothing beyond the machine. A small cloud deployment, one 2-vCPU, 8 GB instance running continuously plus a few GB of storage, is on the order of tens of dollars a month. A GPU instance for batched generation costs more and should scale to zero when idle. These figures assume list prices and no measured load.

## 7. Monitoring
Metrics proposed for tracking retrieval quality in production:
- precision@k and recall@k on a maintained gold set, recomputed after each index or corpus change.
- Refusal rate on unanswerable and sensitive queries, split by reason (threshold, filter, citation).
- Citation rate: share of generated answers whose cited pages were retrieved.
- Response faithfulness: proposed as a claim-level entailment check against the cited passages. It is not measured in this submission; the lexical overlap check is not a substitute.

The refusal threshold (2.0 on the reranker score) was chosen from the scores of these 18 questions, so the 10/10 and 8/8 results are in-sample; a held-out set is needed to validate it.
