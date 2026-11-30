# Part 2: RAG System (Technical Manual Q&A)

Part 1 (anomaly detection) is in a separate repo: https://github.com/prasannakumaran-30/exactspacet1

## Overview
Retrieval-Augmented Generation over 11 technical PDFs (cyclone separators, dust collectors, SOPs, emission control). Returns cited answers or refuses when manuals don't cover the question.

## Setup
```bash
cd prototype
pip install pypdf sentence-transformers faiss-cpu transformers torch numpy
# Optional OCR for scanned pages:
#   Windows: install Tesseract from UB Mannheim, add to PATH
#   pip install pytesseract pdf2image Pillow
```

## Run
```bash
cd Task2/prototype
python rag_prototype.py --build   # downloads model on first run
python rag_prototype.py --ask "What is dust collector C series?"
# optional: $env:HF_HUB_OFFLINE = "1"
python eval.py
```

## Models (free/open)
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Generator: Qwen/Qwen2.5-0.5B-Instruct

## Corpus
11 PDFs in docs/ (cyclone separators, dust collectors, SOPs, emission control). 13 pages are scanned/low-text and skipped. Index: 608 chunks.

## Known limitations
- Sensitive filter is a keyword regex: blocked 4/4 eval prompts and 6/6 hand-written phrasings. Not an independent test.
- Generation evaluated on the earlier run only; answer correctness not measured.
- Sample PDFs removed from repo; source: company Drive folder.

## Structure
- architecture_diagram.pptx
- notes.md
- prototype/rag_prototype.py
- prototype/README.md
- prototype/docs/ (README only; add PDFs locally)
- prototype/evaluation.csv
