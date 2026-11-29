"""Minimal RAG prototype for technical-manual Q&A (Part 2).

Free/open-source only: pypdf, sentence-transformers, FAISS, transformers.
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
        paras = [x for x in re.split(r"\n\s*\n", txt) if x.strip()]
        buf = ""
        for para in paras:
            # split long paragraphs by sentences
            if len(para) > CHUNK_SIZE:
                sents = re.split(r"(?<=[.!?])\s+", para)
                for s in sents:
                    if len(s) > CHUNK_SIZE:
                        # split at word boundaries
                        words = s.split()
                        cur = ""
                        for w in words:
                            if len(cur) + len(w) + 1 <= CHUNK_SIZE:
                                cur += (" " if cur else "") + w
                            else:
                                if cur.strip():
                                    chunks.append({"file": pg["file"], "page": pg["page"], "text": cur.strip()})
                                cur = w
                        if cur.strip():
                            chunks.append({"file": pg["file"], "page": pg["page"], "text": cur.strip()})
                    else:
                        if len(buf) + len(s) <= CHUNK_SIZE:
                            buf += (" " if buf else "") + s
                        else:
                            if buf.strip():
                                chunks.append({"file": pg["file"], "page": pg["page"], "text": buf.strip()})
                            buf = s
            else:
                if len(buf) + len(para) <= CHUNK_SIZE:
                    buf += ("\n\n" if buf else "") + para
                else:
                    if buf.strip():
                        chunks.append({"file": pg["file"], "page": pg["page"], "text": buf.strip()})
                    buf = para
        if buf.strip():
            chunks.append({"file": pg["file"], "page": pg["page"], "text": buf.strip()})
    # overlap
    for i in range(1, len(chunks)):
        if chunks[i]["file"] == chunks[i-1]["file"] and chunks[i]["page"] == chunks[i-1]["page"]:
            tail = chunks[i-1]["text"][-CHUNK_OVERLAP:]
            chunks[i]["text"] = tail + "\n" + chunks[i]["text"]
    return chunks

def build_index(chunks):
    import numpy as np, faiss
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embs = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    idx = faiss.IndexFlatIP(embs.shape[1])
    idx.add(np.asarray(embs, dtype="float32"))
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(idx, str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"Indexed {len(chunks)} chunks.")

def load_index():
    import faiss, json
    from sentence_transformers import SentenceTransformer
    if _CACHE["index"] is None:
        _CACHE["index"] = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        _CACHE["chunks"] = json.load(open(INDEX_DIR / "chunks.json", encoding="utf-8"))
        _CACHE["embed"] = SentenceTransformer("all-MiniLM-L6-v2")
    return _CACHE["index"], _CACHE["chunks"], None, _CACHE["embed"]

import re
SENSITIVE = [re.compile(r"password|credential|bypass.*safety|disable.*interlock|turn off.*interlock|override.*interlock")]

def guardrails(q, retrieved):
    ql = q.lower()
    if any(p.search(ql) for p in SENSITIVE):
        return "Blocked: sensitive query."
    if not retrieved or max(c.get("dense_score", 0.0) for c in retrieved) < 0.35:
        return "I don't have enough information in the manuals to answer that."
    return None

import re
CIT = re.compile(r"\[([^\[\]]+?)\s+p\.(\d+)\]")
SUPPORT_THRESHOLD = 0.5
STOP = {"the","a","an","of","and","or","to","in","is","are","for","on","with","by","be","that","this","it","as","at","from"}

def _words(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}

def citation_check(answer, retrieved):
    if answer.strip().strip('."\' ').upper() == "NOT_FOUND":
        return "NOT_FOUND"
    text_by_key = {(c["file"], int(c["page"])): c["text"] for c in retrieved}
    units = []
    for line in answer.splitlines():
        line = line.strip(" \t-*•|")
        if line:
            units += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    kept = []
    for u in units:
        refs = [(f.strip(), int(p)) for f, p in CIT.findall(u)]
        if not refs or any(r not in text_by_key for r in refs):
            continue
        claim = _words(CIT.sub("", u))
        source = set().union(*[_words(text_by_key[r]) for r in refs])
        if claim and len(claim & source) / len(claim) >= SUPPORT_THRESHOLD:
            kept.append(u)
    return " ".join(kept) if kept else "CITATION_FAIL"

def retrieve(q, k=5):
    import numpy as np
    idx, chunks, _bm25, model = load_index()
    qe = model.encode([q], normalize_embeddings=True)
    D, I = idx.search(np.asarray(qe, dtype="float32"), k)
    res = []
    for score, i in zip(D[0], I[0]):
        c = dict(chunks[int(i)])
        c["score"] = float(score)
        c["dense_score"] = float(score)
        res.append(c)
    return res

def generate(q, retrieved):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    if _CACHE["llm"] is None:
        _CACHE["tok"] = AutoTokenizer.from_pretrained(model_id)
        _CACHE["llm"] = AutoModelForCausalLM.from_pretrained(model_id)
    tok, mdl = _CACHE["tok"], _CACHE["llm"]
    ctx = "\n\n".join(f"[{c['file']} p.{c['page']}] {c['text']}" for c in retrieved)
    messages = [
        {"role": "system", "content":
         "You answer questions using only the passages provided. "
         "Reply with one or two sentences. End each sentence with a citation in the form [file p.X]. "
         "If the passages do not answer the question, reply exactly: NOT_FOUND."},
        {"role": "user", "content": f"PASSAGES:\n{ctx}\n\nQUESTION: {q}"},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    out = mdl.generate(**inputs, max_new_tokens=120, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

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
        raw = generate(args.ask, ret)
        print("RAW MODEL OUTPUT:\n" + raw + "\n")
        ans = citation_check(raw, ret)
        print("CHECKED:", ans)
        print("\nSOURCES:")
        for c in ret:
            print(f"- {c['file']} p.{c['page']} (score {c['score']:.3f})")

if __name__ == "__main__":
    main()
