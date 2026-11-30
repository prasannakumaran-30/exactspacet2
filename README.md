# Task 2: RAG + LLM system for technical manuals

- architecture_diagram.pptx: pipeline diagram with the final evaluation numbers
- notes.md: design choices, guardrails, results, limitations, scaling and monitoring
- prototype/: runnable code (rag_prototype.py, eval.py, score_answers.py), README with exact run steps, docs/, gold.csv, manual_check.csv, evaluation.csv, summary.json

Quick start: see prototype/README.md.

Final evaluation (22 questions): expected page in top 5 7/8; unanswerable refused 10/10; answerable refused 0/8; sensitive blocked 4/4; model answers correct by hand check 5/8, correct and passing the citation check 0/8. Details and caveats are in notes.md.
