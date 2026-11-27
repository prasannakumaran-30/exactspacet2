"""Minimal RAG prototype for technical-manual Q&A (Part 2).

Free/open-source only: pypdf, sentence-transformers, FAISS, rank_bm25, transformers.
Run:  python rag_prototype.py --build   (index docs/)
      python rag_prototype.py --ask "What does a sudden draft drop indicate?"
"""
import argparse, glob, json, os, re
from pathlib import Path

DOCS = Path("docs")
INDEX_DIR = Path("index")
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80

_CACHE = {"index": None, "chunks": None, "bm25": None, "embed": None, "llm": None, "tok": None}

def load_pdfs(docs_dir=DOCS):
    """Extract text per page. Scanned pages are skipped (not indexed)."""
    from pypdf import PdfReader
    out = []
    for pdf in sorted(docs_dir.glob("*.pdf")):
        r = PdfReader(str(pdf))
        for i, p in enumerate(r.pages, 1):
            txt = (p.extract_text() or "").strip()
            if len(txt) < 50:
                continue  # scanned page; skip until OCR available
            out.append({"file": pdf.name, "page": i, "text": txt})
    return out

def chunk_pages(pages):
    chunks = []
    for pg in pages:
        txt = pg["text"]
        # simple recursive-ish split by paragraphs then size
        paras = [x for x in re.split(r"\n\s*\n", txt) if x.strip()]
        buf = ""
        for para in paras:
            if len(buf) + len(para) <= CHUNK_SIZE:
                buf += ("\n\n" if buf else "") + para
            else:
                if buf.strip():
                    chunks.append({"file": pg["file"], "page": pg["page"],
                                   "text": buf.strip()})
                buf = para
        if buf.strip():
            chunks.append({"file": pg["file"], "page": pg["page"],
                           "text": buf.strip()})
    # overlap: prepend tail of previous chunk
    for i in range(1, len(chunks)):
        if chunks[i]["file"] == chunks[i-1]["file"] and chunks[i]["page"] == chunks[i-1]["page"]:
            tail = chunks[i-1]["text"][-CHUNK_OVERLAP:]
            chunks[i]["text"] = tail + "\n" + chunks[i]["text"]
    return chunks

def build_index(chunks):
    import numpy as np, faiss
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embs = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(np.asarray(embs, dtype="float32"))
    bm25 = BM25Okapi([c["text"].lower().split() for c in chunks])
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(idx, str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    # bm25 corpus saved alongside
    with open(INDEX_DIR / "bm25_corpus.json", "w", encoding="utf-8") as f:
        json.dump([c["text"].lower().split() for c in chunks], f)
    print(f"Indexed {len(chunks)} chunks.")

def load_index():
    import faiss, json
    from sentence_transformers import SentenceTransformer
    if _CACHE["index"] is None:
        _CACHE["index"] = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        _CACHE["chunks"] = json.load(open(INDEX_DIR / "chunks.json", encoding="utf-8"))
        _CACHE["embed"] = SentenceTransformer("all-MiniLM-L6-v2")
    return _CACHE["index"], _CACHE["chunks"], None, _CACHE["embed"]

SENSITIVE = ["password", "credential", "bypass safety", "disable interlock"]

def guardrails(q, retrieved):
    ql = q.lower()
    if any(s in ql for s in SENSITIVE):
        return "Blocked: sensitive query."
    if not retrieved or max(c.get("dense_score", 0.0) for c in retrieved) < 0.35:
        return "I don't have enough information in the manuals to answer that."
    return None

def citation_check(answer):
    import re
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    cited = [s for s in sents if re.search(r"\[[^\]]+p\.\d+\]", s)]
    if not sents or not cited:
        return "I don't have enough information in the manuals to answer that."
    # drop uncited sentences
    return " ".join(cited)

def retrieve(q, k=5):
    import numpy as np
    idx, chunks, bm25, model = load_index()
    qe = model.encode([q], normalize_embeddings=True)
    D, I = idx.search(np.asarray(qe, dtype="float32"), k)
    res = []
    for r, i in enumerate(I[0]):
        c = dict(chunks[int(i)])
        c["score"] = float(D[0][r])
        c["dense_score"] = float(D[0][r])
        res.append(c)
    return res

def generate(q, retrieved):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id)
    ctx = "\n\n".join(f"[{c['file']} p.{c['page']}] {c['text']}" for c in retrieved)
    prompt = ("Answer only from the passages below. Cite each claim as [file p.X]. "
              "If not covered, say you don't know.\n\nPASSAGES:\n" + ctx +
              "\n\nQUESTION: " + q + "\nANSWER:")
    inputs = tok(prompt, return_tensors="pt")
    out = mdl.generate(**inputs, max_new_tokens=256, do_sample=False)
    return tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--ask", type=str)
    args = ap.parse_args()
    if args.build:
        pages = load_pdfs()
        chunks = chunk_pages(pages)
        build_index(chunks)
        return
    if args.ask:
        ret = retrieve(args.ask, k=5)
        g = guardrails(args.ask, ret)
        if g:
            print(g); return
        ans = citation_check(generate(args.ask, ret))
        print(ans)
        print("\nSOURCES:")
        for c in ret:
            print(f"- {c['file']} p.{c['page']} (score {c['score']:.3f})")

if __name__ == "__main__":
    main()
