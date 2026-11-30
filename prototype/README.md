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
docs/ holds the 11 PDFs from the assignment corpus. docs_synthetic/ holds 5 short synthetic PDFs: copy them into docs/ to try the pipeline without the corpus (results will differ from those reported).

## Run
    python rag_prototype.py --build      # extract, chunk and index (608 chunks for the corpus)
    python rag_prototype.py --ask "What is the recommended way to clean the rotary valve?"
    python eval.py                       # retrieval, refusal and generated answers -> evaluation.csv
    python score_answers.py              # citation, copy and faithfulness checks -> evaluation.csv, summary.json

## evaluation.csv columns
- hit_at_5, page_precision_at_5, recall_at_5, mrr: retrieval against gold.csv pages
- top_rrf_score: fused rank score of the top passage (a rank score, not a similarity)
- refused: 1 if the guardrails refused the question
- retrieved_top3: the top three retrieved pages (not the pages the model cited)
- word_overlap_pass, citation_check_pass, copied_from_passage, faithful: answer checks (see notes.md, section 3)

Results and limitations: ../notes.md
