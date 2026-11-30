# Task 2 notes

## How the system works
Each PDF is read page by page with pypdf (scanned pages have no text and are skipped) and split into 600-character chunks with an 80-character overlap. The 11 manuals give 608 chunks. Every chunk keeps its file name and page number so answers can be cited.

A question goes through a sensitive-query filter first. If it passes, I expand a few terms with a synonym map, search both a FAISS index (all-MiniLM-L6-v2 embeddings) and a BM25 index, merge the two rankings with reciprocal rank fusion, and rerank the top candidates with a cross-encoder (ms-marco-MiniLM-L-6-v2). If the best reranker score is below 2.0, the system says it can't answer from the manuals. Otherwise Qwen2.5-0.5B writes an answer from the top passages, and a citation check keeps only sentences that cite a retrieved page. If nothing survives, it returns the most relevant sentences from the passages instead.

## Why I built it this way
I started with dense search only. It missed questions where the manual uses different words from the question, and it was weak on exact terms like part names. Adding BM25 covers the exact terms, and RRF lets me combine the two without tuning score scales against each other. The reranker made the ranking noticeably more stable, and its score turned out to be a better refusal signal than the raw embedding similarity, which barely differed between answerable and unanswerable questions.

The synonym map exists because of one question in the brief, "What does a sudden draft drop indicate?". The manuals talk about pressure differential and static pressure rather than draft, so plain search never connected them.

Two bugs changed the results along the way. Long paragraphs were never being split, so some chunks were over 5,000 characters and MiniLM only embedded the first part of them; splitting by sentence fixed that. And the synthetic sample PDFs I had added were being retrieved ahead of the real manuals, so I removed them from the evaluation corpus.

## Guardrails
The sensitive filter is a regular expression that looks for a verb like disable, bypass, override, or turn off next to a target like interlock, lockout, safety, or limit, plus anything asking for a password. It blocked 4 of the 4 sensitive questions. It is a keyword filter, so a reworded request could get through.

The refusal gate refused 10 of 10 unanswerable questions and 0 of 8 answerable ones. I picked the 2.0 threshold by looking at the reranker scores of these same questions, so this result is in-sample and needs a separate question set to confirm.

## Results
I evaluated 22 questions: 8 answerable, 10 unanswerable, and 4 sensitive. The full per-question output is in prototype/evaluation.csv.

| What I measured | Result |
|---|---|
| Expected page in the top 5 (answerable) | 8/8 |
| Mean reciprocal rank (answerable) | 0.88 |
| Unanswerable questions refused | 10/10 |
| Answerable questions wrongly refused | 0/8 |
| Sensitive questions blocked | 4/4 |
| Generated answers that pass the citation check | 2/8 |
| Generated answers that mostly copy a passage | 4/8 |
| Generated answers I count as faithful | 0/8 |

Retrieval and refusal work on this set. Answer generation does not yet: the 0.5B model often pastes passage text instead of answering, and none of its answers passed both the citation and copy checks.

## What I'd do next
The test set is too easy to trust the retrieval number. All 8 answerable questions come from 4 pages, so I'd write 30 or more questions spread across all 11 manuals. I'd tune the refusal threshold on one set and report it on another. For generation I'd try the 1.5B model (I couldn't run it with 2.3 GB of free RAM) and number the passages in the prompt so citations are easier for the model to get right. Faithfulness here is an automated check, so I'd also score a sample of answers by hand.

## Scaling
At 10 times the documents there would be about 6,080 chunks, roughly 9 MB of vectors. A flat FAISS index still copes with that, but I'd move to an HNSW index in Qdrant or Weaviate and only re-embed PDFs that change.

For 100 or more users at once, retrieval and reranking are cheap enough on CPU. Generation is the bottleneck, so I'd put it behind an API with a queue, serve the model with vLLM or TGI to batch requests, and cache frequent questions.

To keep cost down, I'd run retrieval on a small CPU instance and generation on a serverless GPU that shuts off when idle. These are estimates; I haven't measured them.

## Monitoring
I'd track precision, recall, and MRR on a fixed question set after every change to the documents or index, the refusal rate and why each refusal happened, how often answers pass the citation check or copy a passage, and faithfulness on a hand-checked sample.
