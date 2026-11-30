# Task 2: RAG + LLM system for technical manuals

- architecture_diagram.pptx: pipeline diagram with the final evaluation numbers
- notes.md: design choices, guardrails, results, limitations, scaling and monitoring
- prototype/: runnable code (rag_prototype.py, eval.py, score_answers.py), README with exact run steps, docs/, gold.csv, evaluation.csv, summary.json

Quick start: see prototype/README.md.

Final evaluation (22 questions): hit@5 8/8; unanswerable refused 10/10; answerable refused 0/8; sensitive blocked 4/4; faithful generated answers 0/8. Caveats are in notes.md, sections 4 and 5.
