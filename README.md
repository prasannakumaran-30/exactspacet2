# Part 2: RAG System (Technical Manual Q&A)

Part 1 (anomaly detection) is in a separate repo: https://github.com/prasannakumaran-30/exactspacet1

## Run
```bash
cd prototype
pip install pypdf sentence-transformers faiss-cpu transformers torch numpy
python rag_prototype.py --build
python rag_prototype.py --ask "What is dust collector C series?"
```

## Known limitations
- Retrieval hit@5 = 2/7 on 7 answerable questions.
- Refusal threshold 0.35 is initial, not validated (dense scores overlap).
- Sensitive filter is a basic keyword filter (blocked 1/5 paraphrases).
- Generation evaluated on 3 runs; answer correctness not measured.
- Sample PDFs removed from repo; source: company Drive folder.