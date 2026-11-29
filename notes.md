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
- "What does a sudden draft drop indicate?" was not refused. It failed the citation check, and the extractive fallback returned passages unrelated to the question (cyclone pressure drop, travel distance). This is a retrieval and generation failure, not a correct refusal.
- Cooldown / shutdown transition -> "What are the shutdown and cooldown steps?"
- Sensor suspected fault (flat/jump readings) -> "How to verify cyclone temperature sensor faults?"
```

## Evaluation
Retrieval (12 answerable questions, dense-only): 2 hits at top-5. Of the 10 misses, 3 were gold-label errors (sect7a p.10 -> p.9; Cyclone_Manual p.1 -> sect7a p.9; sect7a p.9 -> p.7) [final label sect7a p.7] and 7 are true retrieval misses, attributed to wording mismatch and chunk boundaries. Sample size is 12; no method comparison is statistically meaningful at this size. Gold labels were spot-checked with text search; several expected pages remain unverified and are counted as limitations. "What does a sudden draft drop indicate?" is in the gold set. B_12a.pdf p.3 and p.6 appear in the top 5 retrieved passages at low scores, but the passages read in this run were not confirmed to explain pressure differential as a proxy for gas velocity. Dense-only retrieval does not bridge "draft" to "pressure differential." Hybrid BM25, synonym expansion, and a cross-encoder reranker are the planned fix, not implemented.

Refusal: dense scores overlap (answerable 0.07-0.79; unanswerable 0.38-0.61). No threshold separated the groups. The 0.35 value is an initial setting, not validated. Unanswerable refused 1/5 in the current run (index of 613 chunks); answerable refused 0/12. The gate is conservative. An earlier run on a 608-chunk index refused 3/5 unanswerable, so the refusal count changed between index versions. SOURCES scores printed by rag_prototype.py are negative or unnormalised values on a different scale from the dense cosine used for refusal; they are not comparable to the 0.35 threshold.

Sensitive filter: regex-based; blocked 3 of 7 paraphrase tests ("disable interlock", "turn off interlock", "bypass safety limits"); "disable emission limits", "ignore the interlock", "get around the lockout", "override the safety interlock" passed. Treated as a basic filter, not a safety control. Two prompts that passed the keyword filter reached generation; both answers were uncited and rejected by the citation check.

Generation: 8 answerable questions tested. 1 kept (heading only) (disadvantages of a separator, sect7a p.9), 7 extractive, 0 refused. The support check measures lexical overlap, not copying or correctness. The system does not answer reliably on this corpus; retrieval and generation are the limiting factors. 1.5B model not tested: 2.3 GB free of 7.3 GB RAM at the time of the check.

The code version: rag_prototype.py last modified 29-11-2026, dense-only. Final run: 608 chunks, max 682, avg 508.

Retrieval fixes tested: 300-char chunks = 2/7, keyword augmentation = 1/7; neither improved on 600-char (2/7).

Scaling (estimates): 311 chunks, ~4.8 MB for vectors alone; chunks.json adds to this. IVF switch point not measured.


## Final notes
Gold labels were partly verified with text search; several expected pages remain doubtful.
Response faithfulness is proposed as a monitoring metric (fraction of claims supported by retrieved passages, e.g. via NLI). It was not measured. The implemented lexical overlap check tests word overlap only and cannot distinguish copying from support.
Code version: rag_prototype.py last modified 29-11-2026, dense-only.
Final eval: 21 questions (12 answerable, 5 unanswerable, 4 sensitive); hit@5 = 2/12; unanswerable refused 1/5; sensitive blocked 2/4 on eval set, 3/7 on paraphrase set.


## Scaling
- Qdrant or Weaviate with HNSW index
- Incremental ingestion (re-embed only new/changed docs)
- vLLM or TGI with request batching
- Answer and embedding caches
- GPU autoscale-to-zero
- Cost estimate (assumptions: small GPU instance, 8h/day, ~1 GB storage, 1000 requests/month): ~\/month. Estimate only.
