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
