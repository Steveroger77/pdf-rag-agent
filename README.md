# ⬡ NEXUS · PDF Intelligence System

> A production-grade **Retrieval-Augmented Generation (RAG)** agent for PDF document analysis, summarization, and context-aware Q&A — powered by **Ollama Mistral** running 100% locally.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Mistral-orange?style=flat-square)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## ✨ Features

| Feature | Details |
|---|---|
| 📄 PDF Ingestion | PyMuPDF extracts text from any text-based PDF |
| ✂️ Intelligent Chunking | Recursive character splitting with configurable overlap |
| 🧲 Semantic Embeddings | `all-MiniLM-L6-v2` via SentenceTransformers (runs locally) |
| 🗄️ Vector Store | FAISS IndexFlatL2 for fast similarity search |
| 🤖 LLM | Ollama Mistral — fully offline, no API keys |
| 💬 Context-Aware QA | Top-K chunk retrieval → grounded answer generation |
| 📝 Document Summary | Full-document structured summary with key findings |
| 🎨 Glassmorphic UI | Futuristic dark UI with animated background |

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    Browser (UI)                     │
│          Glassmorphic React-free Frontend           │
└───────────────────┬─────────────────────────────────┘
                    │ HTTP REST
┌───────────────────▼─────────────────────────────────┐
│               Flask API Server (app.py)             │
│  /api/upload  /api/ask  /api/summarize  /api/stats  │
└───────────────────┬─────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────┐
│            PDFRagAgent (agent/rag_agent.py)         │
│                                                     │
│  ┌──────────────┐   ┌──────────────┐               │
│  │  PyMuPDF     │   │  Text        │               │
│  │  PDF Reader  │──▶│  Splitter    │               │
│  └──────────────┘   └──────┬───────┘               │
│                             │ chunks                │
│                    ┌────────▼────────┐              │
│                    │ SentenceTransf. │              │
│                    │ Embedder        │              │
│                    └────────┬────────┘              │
│                             │ float32 vectors       │
│                    ┌────────▼────────┐              │
│                    │  FAISS Index    │◀─ query vecs │
│                    │  (in-memory)    │──▶ top-K ids │
│                    └────────┬────────┘              │
│                             │ retrieved chunks      │
│                    ┌────────▼────────┐              │
│                    │  Ollama Mistral │              │
│                    │  (LLM)         │              │
│                    └────────┬────────┘              │
│                             │ grounded answer       │
└─────────────────────────────┼───────────────────────┘
                              ▼
                        JSON Response
```

### Data Flow

1. **Ingest** — PyMuPDF reads the PDF page-by-page and concatenates text
2. **Chunk** — `RecursiveCharacterTextSplitter` splits into 800-char chunks with 150-char overlap
3. **Embed** — `all-MiniLM-L6-v2` encodes each chunk into a 384-dim vector
4. **Index** — All vectors stored in FAISS `IndexFlatL2` (exact L2 search)
5. **Query** — User question is embedded; FAISS returns top-5 nearest chunks
6. **Generate** — Chunks + question sent to Ollama Mistral with a strict grounding prompt
7. **Return** — Answer + source previews returned as JSON, rendered in UI

---

## 🚀 Setup & Run

### Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ |
| [Ollama](https://ollama.com) | Latest |
| RAM | 8 GB+ (16 GB recommended for Mistral 7B) |

---

### Step 1 — Install Ollama & Pull Mistral

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download installer from https://ollama.com/download

# Pull the Mistral model
ollama pull mistral

# Verify it works
ollama run mistral "Hello!"
```

---

### Step 2 — Clone & Install Python Dependencies

```bash
# Clone repository
git clone https://github.com/your-username/pdf-rag-agent.git
cd pdf-rag-agent

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/macOS
# OR
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

### Step 3 — Configure Environment (Optional)

```bash
cp .env.example .env
# Edit .env to change model, chunk size, port, etc.
```

---

### Step 4 — Start Ollama Server

```bash
# In a separate terminal (if not already running)
ollama run mistral
```

---

### Step 5 — Launch NEXUS

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 🎮 Usage

1. **Upload** — Drag and drop (or click) to upload a PDF
2. **Wait** — The agent extracts, chunks, and indexes the document (~5–15 seconds)
3. **Ask** — Type any question about the document
4. **Summarize** — Click the ⚡ button for a full structured summary
5. **Sources** — Each answer shows the retrieved context chunks

### Example Questions

```
Summarize the document
What methodology was used in the study?
What are the key findings?
List the main recommendations
What data sources were used?
What is the conclusion?
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `flask` | Web framework & REST API |
| `flask-cors` | Cross-origin request handling |
| `PyMuPDF` | PDF text extraction |
| `langchain` | Text splitting utilities |
| `langchain-ollama` | Ollama LLM integration |
| `sentence-transformers` | Local embedding model |
| `faiss-cpu` | Vector similarity search |
| `python-dotenv` | Environment variable management |
| `numpy` | Vector operations |

---

## ⚙️ Configuration

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `mistral` | LLM model to use |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer embedding model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |
| `PORT` | `5000` | Flask server port |

---

## 🔌 API Reference

### `POST /api/upload`
Upload a PDF file for ingestion.
- Body: `multipart/form-data` with `file` field
- Returns: `{ success, filename, pages, chunks, chars, message }`

### `POST /api/ask`
Ask a question about the loaded document.
- Body: `{ "question": "..." }`
- Returns: `{ answer, sources, chunks_used }`

### `POST /api/summarize`
Generate a structured document summary.
- Returns: `{ answer, sources, chunks_used }`

### `GET /api/stats`
Get current document and model stats.
- Returns: `{ doc_name, chunks, indexed, chars, model, embed_model }`

### `POST /api/reset`
Clear the current document from memory.
- Returns: `{ success, message }`

---

## 🧠 Design Decisions & Trade-offs

### Why FAISS over Chroma/Pinecone?
- **No server required** — FAISS runs in-process, zero extra dependencies
- **Speed** — IndexFlatL2 is exact and very fast for up to ~100k chunks
- **Trade-off**: No persistence (index resets on server restart); for production, use `faiss.write_index`

### Why SentenceTransformers (local) over OpenAI embeddings?
- **Privacy** — Documents never leave the machine
- **Cost** — Zero API cost
- **Trade-off**: `all-MiniLM-L6-v2` (384-dim) is slightly less capable than `text-embedding-3-large` (3072-dim); can be swapped for `all-mpnet-base-v2` for better quality

### Why Mistral via Ollama?
- **Fully offline** — No API keys, no data egress
- **Quality** — Mistral 7B Instruct is excellent for RAG tasks
- **Trade-off**: Slower than GPT-4 API (~5–15 sec per response on CPU)

### Chunking Strategy
- `RecursiveCharacterTextSplitter` preserves semantic boundaries (paragraphs → sentences → words)
- 800 chars ≈ 150–200 tokens — fits well in Mistral's context with 5 chunks + prompt

---

## 📁 Project Structure

```
pdf-rag-agent/
├── app.py                  # Flask API server
├── agent/
│   ├── __init__.py
│   └── rag_agent.py        # Core RAG pipeline
├── templates/
│   └── index.html          # Glassmorphic UI
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🛠️ Troubleshooting

mostly in the first run you may get this model requires more that 8 gb to run so you ignore it and relaunch the model. it might take some time as the model is slow but yo will get the results and also mostly use short documents for testing as it takes less time

---

## 📄 License

MIT © 2024 — Built for Slooze AI Engineering Challenge
