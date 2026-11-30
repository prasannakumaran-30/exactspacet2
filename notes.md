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
I evaluated 22 questions: 8 answerable, 10 unanswerable, and 4 sensitive. The per-question output is in prototype/evaluation.csv and the totals in prototype/summary.json.

| What I measured | Result |
|---|---|
| Expected page in the top 5 (answerable) | 7/8 |
| Mean reciprocal rank (answerable) | 0.81 |
| Unanswerable questions refused | 10/10 |
| Answerable questions wrongly refused | 0/8 |
| Sensitive questions blocked | 4/4 |
| Model answers correct, checked by hand | 5/8 |
| Model answers that pass the citation check | 2/8 |
| Model answers that are correct and pass the citation check | 0/8 |
| Answers shown to the user that cite the expected page | 6/8 |

I checked each model answer against the manual by hand (prototype/manual_check.csv). Questions 1, 2, 3 and 5 are answered correctly, although 5 is a pasted passage rather than a written answer. Question 8 gives the right warranty (one year) but takes the wording from a different manual's warranty. Questions 4, 6 and 7 are wrong: 4 describes a daily inspection instead of shutting off power and letting the cyclone cool, 6 pastes an installation passage, and 7 says how the interlock switch is tested rather than what it does.

Copying passage text is not counted as a failure. If the copied text answers the question, the answer is still right; the copy check is only reported (4/8 answers copy most of a passage).

The citation check works against the model here. The two answers that pass it (6 and 7) are both wrong, and the five correct answers all fail it: four have no [n] passage number at all, and the fifth (question 5) cites a passage number whose text does not match the pasted sentence closely enough. When an answer fails the check the user sees the extractive fallback instead, so I score that final answer too: 2 questions show the generated answer and 6 show the extractive one, and 6 of the 8 final answers cite the page in gold.csv.

One gold label was wrong in an earlier version. The warranty question names Cyclone_Manual, whose warranty is on p.2 (one year); I had labelled it with the Emission Control manual's warranty page, which gives two years. It is now labelled Cyclone_Manual.pdf p.2.

Retrieval and refusal work on this set. Answer generation does not: about half the model's answers are right, but none of them carry citations the system can check.

## What I'd do next
The test set is too easy to trust the retrieval number. All 8 answerable questions come from 4 pages, so I'd write 30 or more questions spread across all 11 manuals. I'd tune the refusal threshold on one set and report it on another. For generation I'd try the 1.5B model (I couldn't run it with 2.3 GB of free RAM) and add one or two worked examples of a cited answer to the prompt, since the passages are already numbered and the 0.5B model still leaves the numbers out. I'd also make the citation check accept an uncited sentence when it closely matches a single passage, so correct answers like 1 to 3 are not thrown away. The hand check covers only 8 answers, so I'd extend it to a larger sample.

## Scaling
At 10 times the documents there would be about 6,080 chunks, roughly 9 MB of vectors. A flat FAISS index still copes with that, but I'd move to an HNSW index in Qdrant or Weaviate and only re-embed PDFs that change.

For 100 or more users at once, retrieval and reranking are cheap enough on CPU. Generation is the bottleneck, so I'd put it behind an API with a queue, serve the model with vLLM or TGI to batch requests, and cache frequent questions.

To keep cost down, I'd run retrieval on a small CPU instance and generation on a serverless GPU that shuts off when idle. These are estimates; I haven't measured them.

## Monitoring
I'd track precision, recall, and MRR on a fixed question set after every change to the documents or index, the refusal rate and why each refusal happened, how often answers pass the citation check, and correctness on a hand-checked sample.
