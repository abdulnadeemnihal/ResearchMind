# ResearchMind

ResearchMind is a local Retrieval-Augmented Generation (RAG) application for
asking grounded questions about PDF documents. It uses Ollama for embeddings and
chat, FastAPI for the backend, and ChromaDB for vector storage.

## Features

- Upload PDFs with a configurable size limit and searchable overlapping chunks.
- List, switch between, and delete indexed documents.
- Ask document-scoped questions and receive structured answers with validated,
  clickable page citations.
- Generate PDF-specific questions and inspect their cited source pages.
- Protect API requests with an optional API key and restrict LAN access unless
  a key is configured.
- Reject oversized, encrypted, malformed, and overlong PDFs with clear errors;
  clean up partial index data if indexing fails.
- Evaluate retrieval using manually curated expected-page cases at several
  top-k values.
- Keep document data and inference on your local machine.

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/) running locally
- Ollama models `qwen3.5:4b` and `embeddinggemma`

## Install and run

In PowerShell, from the repository root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen3.5:4b
ollama pull embeddinggemma
python main.py
```

Open <http://localhost:8000/>. The server binds to `127.0.0.1` by default, so
other devices on the network cannot access the API.

## Configuration

Set environment variables before starting the server. Defaults are shown below.

| Variable | Default | Description |
| --- | --- | --- |
| `APP_HOST` | `127.0.0.1` | Bind address when running `python main.py` |
| `PORT` | `8000` | HTTP port |
| `API_KEY` | unset | Requires this key on protected API requests when set |
| `MAX_UPLOAD_BYTES` | `20971520` | Maximum PDF upload size (20 MiB) |
| `MAX_UPLOAD_PAGES` | `300` | Maximum pages per PDF |
| `LLM_MODEL` | `qwen3.5:4b` | Ollama chat model |
| `EMBED_MODEL` | `embeddinggemma` | Ollama embedding model |
| `CHUNK_SIZE` | `900` | Target maximum chunk characters |
| `CHUNK_OVERLAP` | `150` | Overlap characters between chunks |
| `MIN_CHUNK` | `80` | Discard extracted chunks shorter than this |
| `TOP_K` | `4` | Default number of retrieved chunks |
| `MAX_DISTANCE` | `0.65` | Maximum cosine distance considered relevant |
| `NUM_CTX` | `3072` | Ollama context size |
| `DB_PATH` | `backend/chroma_db` | ChromaDB directory |

For intentional LAN access, set a strong key as well as a non-loopback bind
address. API clients must send the key in the `X-API-Key` header. The browser UI
does not currently provide an API-key prompt, so use it without `API_KEY` only
on the local loopback interface. CORS is not an authentication mechanism.

```powershell
$env:APP_HOST = "0.0.0.0"
$env:API_KEY = "replace-with-a-long-random-secret"
python main.py
```

For a key-protected evaluation run:

```powershell
python eval.py --api-key $env:API_KEY --cases eval_cases.json
```

## Retrieval evaluation

The evaluation checks generated suggestions against their expected pages and
also accepts manually verified cases. Create a JSON array with at least three
question, answer, and page entries checked against the PDF itself. `doc_id` is
optional when a case should search all documents.

```json
[
  {
    "question": "What does this document say about [a specific topic]?",
    "doc_id": "your-uploaded-document-id",
    "answer": "A concise answer checked against the PDF.",
    "expected_pages": [3, 4]
  },
  {
    "question": "How does the document define [a key term]?",
    "answer": "The definition as stated in the document.",
    "expected_pages": [7]
  },
  {
    "question": "What evidence supports [a documented conclusion]?",
    "answer": "The evidence stated in the document.",
    "expected_pages": [10, 11]
  }
]
```

Run the evaluation against the running server:

```powershell
python eval.py --cases eval_cases.json
python eval.py --doc-id your-uploaded-document-id --cases eval_cases.json --top-k 1,2,4,8
```

The script reports expected-page hit rates for both generated and manual
questions at each top-k value, and checks off-topic distances separately.
Manually checked answers are printed beside their results for reviewer
reference; retrieval scoring uses the manually verified expected pages. For a
key-protected server, set `API_KEY` in the evaluation shell or pass
`--api-key your-key`.

## Troubleshooting

- **Ollama connection/model errors:** Start Ollama and pull both configured
  models. If you changed `LLM_MODEL` or `EMBED_MODEL`, pull those model names.
- **Upload rejected:** The API returns a clear error for oversized, malformed,
  encrypted, or text-free PDFs. Raise `MAX_UPLOAD_BYTES` if needed; scanned PDFs
  need OCR before upload.
- **LAN access denied:** Keep the default loopback binding for local use. For
  API-client LAN access, configure both `APP_HOST` and `API_KEY`, then send the
  key in the `X-API-Key` header.
- **Database location:** Set `DB_PATH` to an absolute path if you want to move
  the ChromaDB files.
- **Dependency/import errors:** Activate the virtual environment and run
  `python -m pip install -r requirements.txt` from `backend`.
