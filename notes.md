# Part 2: RAG System - Design Notes

## Corpus
11 PDFs (cyclone separators, dust collectors, SOPs, emission control).
Scanned content exists on individual pages across several files (page-level, not file-level); those pages are skipped until OCR is added.
sect7a.pdf and SOP Cyclone-22022023.pdf are text-rich (not scanned).

## Architecture
Ingestion (pypdf; scanned pages skipped) -> clean -> chunk (~600 chars, 80-char overlap, page metadata)
-> embed (all-MiniLM-L6-v2) -> FAISS (flat, exact, dense cosine)
-> generator (Qwen2.5-0.5B-Instruct, grounded, cited) -> guardrails (dense-score refusal, citation check, keyword sensitive filter).

## Decision log
| Decision | Alternatives rejected | Evidence | Revisit if |
|---|---|---|---|
| Dense only (MiniLM) | Hybrid RRF | eval on original labels: dense 2/7, hybrid 1/7, BM25 1/7 (7 questions) | larger eval set |
| FAISS local | Chroma/Qdrant | zero infra; ~4.8 MB vectors at 10x (estimate) | multi-user concurrent writes needed |
| Qwen2.5-0.5B | flan-t5-base | chosen for expected instruction-following; not compared | RAM/GPU available -> 1.5B |
| Threshold refusal | learned classifier | dense scores overlap (0.07-0.79 vs 0.38-0.61); not validated | adversarial eval shows gaps |

## Guardrails
- Refusal when best dense score among top-5 < 0.35 (initial value; after fixing dense-score computation, answerable 0.07-0.79 and unanswerable 0.38-0.61 overlap, so no dense threshold separates them; future work: score-gap or cross-encoder check).
- Citation check: every answer sentence must contain [file p.X].
- Sensitive-query keyword filter (adversarial test set).


## Scaling
- 10x docs: 311 chunks -> ~3110 chunks; flat index ~3110*384*4 bytes ≈ 4.8 MB; switch to IVF for speed.
- 100+ users: async FastAPI, cache embeddings, batch inference, horizontal replicas.
- Cost: $0 on local CPU only. Cloud estimate assumes serverless CPU + storage.

## Part 1 connection (operator workflow)
Part 1 anomalies -> natural-language question to manual system -> cited answer + source page.
Examples from Part 1 anomalous_periods.csv:
- Uncovered question (e.g., sudden draft drop) -> system correctly refuses, since no manual covers it.
- Cooldown / shutdown transition -> "What are the shutdown and cooldown steps?"
- Sensor suspected fault (flat/jump readings) -> "How to verify cyclone temperature sensor faults?"
```

## Evaluation
Retrieval (7 answerable questions, dense-only, original labels): 2 hits at top-5. Of the 5 misses, 2 were gold-label errors (corrected) and 3 are true retrieval misses, attributed to wording mismatch and chunk boundaries. Sample size is 7; no method comparison is statistically meaningful at this size.

Refusal: dense scores overlap (answerable 0.07-0.79; unanswerable 0.38-0.61). No threshold separated the groups. The 0.35 value is an initial setting, not validated.

Sensitive filter: keyword-based; blocked 1 of 5 paraphrase tests (exact keyword password only). Treated as a basic filter, not a safety control.

Generation: 8 answerable questions tested. 0 kept answers, 8 CITATION_FAIL, 0 NOT_FOUND. The model never returned NOT_FOUND. The one earlier kept answer (copied table text) now fails the support check due to singular/plural word mismatch, showing the check is crude. The support check measures lexical overlap, not copying or correctness. 1.5B model not tested (skipped: 2.4 GB free RAM, needs 3-6 GB). Retrieval fixes tested: 300-char chunks = 2/7, keyword augmentation = 1/7; neither improved on 600-char (2/7).

Scaling (estimates): 311 chunks, ~4.8 MB for vectors alone; chunks.json and the BM25 corpus add to this. IVF switch point not measured.
