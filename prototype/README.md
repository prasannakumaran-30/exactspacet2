# RAG Prototype - Technical Manual Q&A

## Setup
```bash
pip install pypdf sentence-transformers faiss-cpu transformers torch numpy rank-bm25
# Optional OCR for scanned pages:
#   Windows: install Tesseract from UB Mannheim, add to PATH
#   pip install pytesseract pdf2image Pillow
```

## Run
```bash
cd Task2/prototype
python rag_prototype.py --build
python rag_prototype.py --ask "What does a sudden draft drop indicate?"
```

## Models (free/open)
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Generator: Qwen/Qwen2.5-0.5B-Instruct

## Corpus
11 PDFs in docs/ (cyclone separators, dust collectors, SOPs, emission control).
13 pages are scanned/low-text and skipped (see notes.md for the page list).
```

## Evaluation limitations

The eval set has 7 answerable questions, short of the 10 requested. Answerable hit@5 is 1.00 (7 of 7). All 7 answers passed an automated word-overlap check against their top retrieved chunks; this is not a manual check and does not verify correctness. The refusal gate (threshold 2.0, fitted on these same questions) refused 10 of 11 unanswerable questions. The one it did not refuse is: PASTE_QUESTION_HERE. The threshold result is in-sample and not validated on held-out questions.
