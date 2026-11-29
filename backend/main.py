"""ResearchMind AI - minimal local RAG backend (FastAPI + Ollama + ChromaDB).

v2: cleaner chunking (no repeated headers, splits on sentences, no mid-word cuts).

Run:  python main.py
Docs: http://localhost:8000/docs
"""
import hmac
import io
import ipaddress
import json
import logging
import os
import re
import uuid
from collections import Counter
from pathlib import Path

import chromadb
import ollama
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError
from starlette.concurrency import run_in_threadpool

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embeddinggemma")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
MIN_CHUNK = int(os.getenv("MIN_CHUNK", "80"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.65"))
NUM_CTX = int(os.getenv("NUM_CTX", "3072"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
MAX_UPLOAD_PAGES = int(os.getenv("MAX_UPLOAD_PAGES", "300"))
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "chroma_db"))
HOST = os.getenv("APP_HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
API_KEY = os.getenv("API_KEY", "")

if CHUNK_SIZE < 1 or not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_SIZE must be positive and CHUNK_OVERLAP must be smaller")
if MIN_CHUNK < 0 or not 1 <= TOP_K <= 50 or NUM_CTX < 1:
    raise ValueError("MIN_CHUNK, TOP_K, and NUM_CTX must be within their supported ranges")
if MAX_UPLOAD_BYTES < 1 or MAX_UPLOAD_PAGES < 1:
    raise ValueError("MAX_UPLOAD_BYTES and MAX_UPLOAD_PAGES must be positive")
if not 1 <= PORT <= 65535:
    raise ValueError("PORT must be between 1 and 65535")

UPLOAD_LIMIT_DETAIL = f"PDF exceeds the configured {MAX_UPLOAD_BYTES:,}-byte upload limit"

app = FastAPI(title="ResearchMind AI")

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection("papers", metadata={"hnsw:space": "cosine"})


@app.middleware("http")
async def protect_api(request: Request, call_next):
    protected = (
        request.url.path.startswith("/documents")
        or request.url.path in {"/search", "/ask", "/suggested-questions"}
    )
    if protected:
        client_host = request.client.host if request.client else ""
        try:
            is_loopback = ipaddress.ip_address(client_host).is_loopback
        except ValueError:
            is_loopback = False

        if not API_KEY and not is_loopback:
            return JSONResponse(
                status_code=403,
                content={"detail": "LAN API access is disabled; configure API_KEY to allow it"},
            )
        if API_KEY:
            supplied_key = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(supplied_key, API_KEY):
                return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
    return await call_next(request)


@app.middleware("http")
async def limit_upload_request_size(request: Request, call_next):
    if request.url.path == "/documents" and request.method == "POST":
        content_length = request.headers.get("content-length")
        if content_length is None:
            return JSONResponse(
                status_code=411,
                content={"detail": "Upload requests must include a Content-Length header"},
            )
        try:
            request_size = int(content_length)
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
        if request_size < 0:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
        if request_size > MAX_UPLOAD_BYTES + 1024 * 1024:
            return JSONResponse(
                status_code=413,
                content={"detail": UPLOAD_LIMIT_DETAIL},
            )
    return await call_next(request)


# ---------------------------------------------------------------- chunking
def _norm_line(line: str) -> str:
    """Normalise a line so 'Page 3' and 'Page 4' count as the same header."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_boilerplate(pages: list[str]) -> set[str]:
    """Lines that repeat on many pages (running headers/footers, page numbers)."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for text in pages:
        # headers/footers are short; never treat long body lines as boilerplate
        counts.update({_norm_line(l) for l in text.splitlines() if l.strip() and len(l.strip()) <= 120})
    limit = max(3, int(len(pages) * 0.4))
    return {line for line, n in counts.items() if n >= limit}


def clean_page(text: str, boilerplate: set[str]) -> str:
    lines = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if _norm_line(line) in boilerplate:
            continue
        if re.fullmatch(r"\s*(page\s*)?\d+(\s*of\s*\d+)?\s*", line, flags=re.I):
            continue
        lines.append(line.strip())
    return "\n".join(lines)


def split_units(text: str) -> list[str]:
    """Break text into sentence-sized units. Bullets stay as their own units."""
    text = re.sub(r"\n(?=[•●▪\-•]\s)", "\n\n", text)       # bullets start a unit
    units = []
    for block in re.split(r"\n\s*\n", text):
        block = re.sub(r"\s*\n\s*", " ", block).strip()          # un-wrap lines
        if not block:
            continue
        units.extend(s for s in re.split(r"(?<=[.!?;:])\s+", block) if s)
    return units


def hard_split(unit: str, size: int) -> list[str]:
    """Split a very long unit on word boundaries (never mid-word)."""
    words, parts, cur = unit.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > size:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_text(text: str) -> list[str]:
    units = []
    for u in split_units(text):
        units.extend(hard_split(u, CHUNK_SIZE) if len(u) > CHUNK_SIZE else [u])

    chunks, cur = [], []
    cur_len = 0
    for u in units:
        if cur and cur_len + len(u) + 1 > CHUNK_SIZE:
            chunks.append(" ".join(cur))
            # carry over trailing units as overlap
            overlap, size = [], 0
            for prev in reversed(cur):
                if size + len(prev) > CHUNK_OVERLAP:
                    break
                overlap.insert(0, prev)
                size += len(prev) + 1
            cur, cur_len = overlap, size
        cur.append(u)
        cur_len += len(u) + 1
    if cur:
        chunks.append(" ".join(cur))

    return [c for c in chunks if len(c) >= MIN_CHUNK]


def embed(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def retrieve(question: str, doc_id: str | None = None, top_k: int | None = None):
    if doc_id:
        stored = collection.get(where={"doc_id": doc_id}, include=["metadatas"])
        if not stored["ids"]:
            raise HTTPException(404, "Document not found")
    kwargs = {
        "query_embeddings": embed([question]),
        "n_results": top_k or TOP_K,
    }
    if doc_id:
        kwargs["where"] = {"doc_id": doc_id}
    result = collection.query(**kwargs)
    documents = (result.get("documents") or [[]])[0] or []
    metadatas = (result.get("metadatas") or [[]])[0] or []
    distances = (result.get("distances") or [[]])[0] or []
    matches = [
        {"text": text, "metadata": metadata, "distance": distance}
        for text, metadata, distance in zip(documents, metadatas, distances)
        if text and metadata and distance is not None
    ]
    if not matches:
        raise HTTPException(404, "No matching documents or indexed chunks found")
    return matches


# ------------------------------------------------------------------- routes
@app.get("/health")
def health():
    return {"status": "ok", "chunks_stored": collection.count()}


@app.get("/documents")
def list_documents():
    """One entry per uploaded PDF, for the UI's document list."""
    metas = collection.get(include=["metadatas"])["metadatas"]
    docs: dict[str, dict] = {}
    for m in metas:
        d = docs.setdefault(
            m["doc_id"], {"doc_id": m["doc_id"], "filename": m["filename"], "chunks": 0, "last_page": 0}
        )
        d["chunks"] += 1
        d["last_page"] = max(d["last_page"], m["page"])
    return sorted(docs.values(), key=lambda d: d["filename"].lower())


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, UPLOAD_LIMIT_DETAIL)
    return await run_in_threadpool(index_document, filename, contents)


def index_document(filename: str, contents: bytes):
    try:
        reader = PdfReader(io.BytesIO(contents))
        if reader.is_encrypted:
            raise HTTPException(400, "Encrypted PDFs are not supported; upload an unencrypted PDF")
        if len(reader.pages) > MAX_UPLOAD_PAGES:
            raise HTTPException(413, f"PDF exceeds the {MAX_UPLOAD_PAGES}-page limit")
        raw_pages = [(page.extract_text() or "") for page in reader.pages]
    except HTTPException:
        raise
    except (PdfReadError, PdfStreamError, ValueError) as error:
        raise HTTPException(400, "Invalid or unreadable PDF file") from error

    boilerplate = find_boilerplate(raw_pages)
    doc_id = uuid.uuid4().hex
    ids, texts, metas = [], [], []

    for page_num, raw in enumerate(raw_pages, start=1):
        for i, piece in enumerate(chunk_text(clean_page(raw, boilerplate))):
            ids.append(f"{doc_id}-p{page_num}-c{i}")
            texts.append(piece)
            metas.append({"doc_id": doc_id, "filename": filename, "page": page_num})

    if not texts:
        raise HTTPException(422, "No extractable text (scanned PDFs require OCR)")

    try:
        for i in range(0, len(texts), 32):
            batch = slice(i, i + 32)
            collection.add(
                ids=ids[batch],
                documents=texts[batch],
                metadatas=metas[batch],
                embeddings=embed(texts[batch]),
            )
    except Exception as error:
        try:
            collection.delete(where={"doc_id": doc_id})
        except Exception:
            logger.exception("Could not remove partially indexed chunks for document %s", doc_id)
            raise HTTPException(
                500,
                "Indexing failed and partial chunks could not be removed; check the server logs",
            ) from error
        logger.exception("Indexing failed for document %s; partial chunks were removed", doc_id)
        raise HTTPException(500, "Indexing failed; partial document chunks were removed") from error

    return {
        "doc_id": doc_id,
        "filename": filename,
        "pages": len(reader.pages),
        "chunks": len(texts),
        "removed_repeated_lines": sorted(boilerplate)[:5],
    }


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    collection.delete(where={"doc_id": doc_id})
    return {"deleted": doc_id}


class Question(BaseModel):
    question: str = Field(min_length=1)
    doc_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value

    @field_validator("doc_id")
    @classmethod
    def document_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Document ID must not be blank")
        return value


class SuggestionRequest(BaseModel):
    doc_id: str | None = None

    @field_validator("doc_id")
    @classmethod
    def document_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Document ID must not be blank")
        return value


@app.post("/suggested-questions")
def suggested_questions(req: SuggestionRequest):
    if collection.count() == 0:
        raise HTTPException(400, "Upload a document first")

    kwargs = {"include": ["documents", "metadatas"]}
    if req.doc_id:
        kwargs["where"] = {"doc_id": req.doc_id}
    stored = collection.get(**kwargs)

    chunks = []
    for text, meta in zip(stored["documents"], stored["metadatas"]):
        chunks.append((meta["page"], f"[{meta['filename']}, p.{meta['page']}]\n{text}"))
    chunks.sort(key=lambda item: item[0])

    if len(chunks) > 8:
        indexes = {round(i * (len(chunks) - 1) / 7) for i in range(8)}
        sampled_chunks = [chunks[index] for index in sorted(indexes)]
    else:
        sampled_chunks = chunks
    context = "\n\n".join(text for _, text in sampled_chunks)
    if not context:
        raise HTTPException(404, "Document has no indexed text")

    prompt = (
        "Generate 8 useful questions that a reader could answer using ONLY the document "
        "context below. Prefer specific, substantive questions such as hashing, B+ trees, "
        "definitions, comparisons, examples, advantages, disadvantages, and algorithms. "
        "Do not include generic questions or questions requiring outside knowledge. "
        "Return a JSON object with exactly one 'questions' array. Each item needs "
        "'question' and 'pages' fields. "
        "Pages must be source page numbers from the chunk labels and must be integers.\n\n"
        f"Context:\n{context}"
    )
    suggestions = None
    for attempt in range(2):
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
            think=False,
            format="json",
            options={"num_ctx": NUM_CTX, "temperature": 0.1 if attempt else 0.2},
        )
        content = response["message"]["content"].strip()
        try:
            parsed = json.loads(content)
            suggestions = parsed.get("questions") if isinstance(parsed, dict) else parsed
            if isinstance(suggestions, list):
                break
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
        suggestions = None

    if suggestions is None:
        raise HTTPException(502, "The model did not return valid question JSON")

    clean = []
    valid_pages = {page for page, _ in chunks}
    for item in suggestions:
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        pages = item.get("pages", [])
        if isinstance(question, str) and question.strip() and isinstance(pages, list):
            cited_pages = {
                page
                for page in pages
                if isinstance(page, int)
                and not isinstance(page, bool)
                and page in valid_pages
            }
            if not cited_pages:
                continue
            clean.append({
                "question": question.strip(),
                "pages": sorted(cited_pages),
            })
        if len(clean) == 8:
            break
    if not clean:
        raise HTTPException(502, "The model did not generate any questions")
    return {"questions": clean}


@app.post("/search")
def search(q: Question):
    """Retrieval only - use this to judge retrieval quality separately from the LLM."""
    if collection.count() == 0:
        raise HTTPException(400, "Upload a document first")
    matches = retrieve(q.question, q.doc_id, q.top_k)
    return [
        {
            "text": match["text"],
            "filename": match["metadata"]["filename"],
            "page": match["metadata"]["page"],
            "distance": match["distance"],
        }
        for match in matches
    ]


@app.post("/ask")
def ask(q: Question):
    if collection.count() == 0:
        raise HTTPException(400, "Upload a document first")

    matches = retrieve(q.question, q.doc_id, q.top_k)
    if min(match["distance"] for match in matches) > MAX_DISTANCE:
        return {
            "answer": "I could not find this in the uploaded documents.",
            "citations": [],
            "verified": False,
        }

    sources = {
        f"S{index}": match
        for index, match in enumerate(matches, start=1)
    }
    context = "\n\n".join(
        f"[{source_id}] {match['metadata']['filename']}, "
        f"p.{match['metadata']['page']}\n{match['text']}"
        for source_id, match in sources.items()
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a research assistant. Answer only from the provided context. "
                "Return a JSON object with a non-empty 'answer' string and a 'citations' "
                "array containing only source IDs (such as S1) that directly support "
                "the answer. Keep source IDs out of the answer text and do not invent "
                "IDs. If the context does not answer the "
                "question, say so and return an empty citations array."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q.question}"},
    ]
    response = ollama.chat(
        model=LLM_MODEL,
        messages=messages,
        stream=False,
        think=False,
        format="json",
        options={"num_ctx": NUM_CTX, "temperature": 0.2},
    )
    try:
        parsed = json.loads(response["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise HTTPException(502, "The model did not return valid answer JSON") from error
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str) or not parsed["answer"].strip():
        raise HTTPException(502, "The model returned an invalid answer shape")

    references = parsed.get("citations", [])
    if not isinstance(references, list):
        references = []
    citations = []
    citations_valid = True
    seen_pages = set()
    for reference in references:
        match = sources.get(reference) if isinstance(reference, str) else None
        if not match:
            citations_valid = False
            continue
        metadata = match["metadata"]
        page_key = (metadata["filename"], metadata["page"])
        if page_key not in seen_pages:
            citations.append({"filename": metadata["filename"], "page": metadata["page"]})
            seen_pages.add(page_key)
    return {
        "answer": parsed["answer"].strip(),
        "citations": citations,
        "verified": bool(citations) and citations_valid,
    }


@app.get("/documents/{doc_id}/pages/{page}")
def get_document_page(doc_id: str, page: int):
    stored = collection.get(
        where={"$and": [{"doc_id": doc_id}, {"page": page}]},
        include=["documents", "metadatas"],
    )
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    if not documents or not metadatas:
        raise HTTPException(404, "No indexed chunks found for that document page")
    return {
        "filename": metadatas[0]["filename"],
        "page": page,
        "text": "\n\n".join(doc for doc in documents if doc),
    }


# ----------------------------------------------------------------- web UI
# static/index.html is served from the same origin as the API.
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/app/")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
