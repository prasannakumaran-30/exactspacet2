# RAG prototype: Q&A over cyclone manuals

## Setup
Python 3.10 or later.

    pip install pypdf sentence-transformers faiss-cpu transformers torch numpy rank-bm25

Free, open models, downloaded from Hugging Face on the first run:
- sentence-transformers/all-MiniLM-L6-v2 (embeddings)
- cross-encoder/ms-marco-MiniLM-L-6-v2 (reranker)
- Qwen/Qwen2.5-0.5B-Instruct (generator; runs on CPU)

After the first run, set HF_HUB_OFFLINE=1 to work offline.

## Documents
Put the 11 assignment PDFs in docs/. They are included in the submitted zip but not in the public GitHub repository (see docs/README.md). docs_synthetic/ holds 5 short synthetic PDFs: copy them into docs/ to try the pipeline without the corpus (results will differ from those reported).

## Run
    python rag_prototype.py --build      # extract, chunk and index (608 chunks for the corpus)
    python rag_prototype.py --ask "What is the recommended way to clean the rotary valve?"
    python eval.py                       # retrieval, refusal, model answer and final answer -> evaluation.csv
    python score_answers.py              # totals, including the hand check in manual_check.csv -> summary.json

## evaluation.csv columns
- hit_at_5, page_precision_at_5, recall_at_5, mrr: retrieval against the pages in gold.csv
- top_rrf_score: fused rank score of the top passage (a rank score, not a similarity)
- refused: 1 if the guardrails refused the question
- raw_answer: what the model generated
- citation_check_pass: 1 if at least one sentence of raw_answer cites a retrieved passage and shares half its words with it
- copied_from_passage: 1 if most of raw_answer is one unbroken run of passage text (reported, not counted as a failure)
- final_answer, answer_source: what the user sees: the checked model answer ("generated") or the extractive fallback ("extractive")
- final_cites_expected_page: 1 if final_answer cites the page in gold.csv
- retrieved_top5: the five retrieved pages, in rank order

manual_check.csv holds my hand judgement of each raw answer (correct 1/0, with a note). score_answers.py lists any question whose raw answer has changed since the check, so it can be checked again.

Results and limitations: ../notes.md
