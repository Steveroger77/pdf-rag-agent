"""
PDF RAG Agent - Core logic for PDF ingestion, chunking, embedding, and QA
Uses local Ollama Mistral + FAISS vector store + SentenceTransformers embeddings
"""

import os
import re
import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_ollama import OllamaLLM
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ── Configuration ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "mistral")
EMBED_MODEL     = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K           = int(os.getenv("TOP_K", "5"))


class PDFRagAgent:
    """
    End-to-end RAG pipeline for a single PDF document.

    Lifecycle
    ---------
    1. ingest(pdf_bytes)  → extract → chunk → embed → store in FAISS
    2. ask(question)      → embed question → retrieve top-k chunks → LLM answer
    """

    def __init__(self):
        print("[Agent] Loading embedding model …")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.dim      = self.embedder.get_sentence_embedding_dimension()

        print(f"[Agent] Connecting to Ollama ({OLLAMA_MODEL}) …")
        self.llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.2,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self._reset_store()
        print("[Agent] Ready ✓")

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _reset_store(self):
        self.index  = faiss.IndexFlatL2(self.dim)
        self.chunks: list[str] = []
        self.doc_name: str = ""
        self.full_text: str = ""

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vecs.astype("float32")

    # ── Public API ─────────────────────────────────────────────────────────────

    def ingest(self, pdf_bytes: bytes, filename: str) -> dict:
        """Extract text from PDF, chunk it, embed and index."""
        self._reset_store()
        self.doc_name = filename

        # 1. Extract text
        doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages_text = []
        for page in doc:
            pages_text.append(page.get_text("text"))
        self.full_text = "\n\n".join(pages_text)
        doc.close()

        if not self.full_text.strip():
            raise ValueError("No extractable text found in PDF (possibly scanned image).")

        # 2. Chunk
        self.chunks = self.splitter.split_text(self.full_text)

        # 3. Embed & index
        vecs = self._embed(self.chunks)
        self.index.add(vecs)

        return {
            "pages"  : len(pages_text),
            "chunks" : len(self.chunks),
            "chars"  : len(self.full_text),
        }

    def retrieve(self, question: str, k: int = TOP_K) -> list[str]:
        """Return top-k most relevant chunks for the question."""
        if self.index.ntotal == 0:
            return []
        q_vec = self._embed([question])
        k = min(k, self.index.ntotal)
        _, indices = self.index.search(q_vec, k)
        return [self.chunks[i] for i in indices[0] if i < len(self.chunks)]

    def ask(self, question: str) -> dict:
        """Full RAG pipeline: retrieve → build prompt → LLM → return answer."""
        if not self.chunks:
            return {"answer": "⚠️ No document loaded. Please upload a PDF first.", "sources": []}

        relevant = self.retrieve(question)

        context = "\n\n---\n\n".join(
            f"[Chunk {i+1}]\n{chunk}" for i, chunk in enumerate(relevant)
        )

        prompt = f"""You are an expert document analyst. Answer the user's question strictly based on the provided document context. Be thorough, accurate, and well-structured.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

INSTRUCTIONS:
- Answer only from the document context above
- If the context does not contain enough information, say so clearly
- Use bullet points or numbered lists for structured answers when appropriate
- For summaries, cover main themes, key findings, and conclusions
- For methodology questions, describe the approach, tools, and process clearly

ANSWER:"""

        answer = self.llm.invoke(prompt)

        return {
            "answer"  : answer.strip(),
            "sources" : [c[:200] + "…" for c in relevant],
            "chunks_used": len(relevant),
        }

    def summarize(self) -> str:
        """Generate a comprehensive document summary."""
        if not self.full_text:
            return "No document loaded."

        # Use first ~4000 chars + last ~1000 chars for summary context
        sample = self.full_text[:4000]
        if len(self.full_text) > 5000:
            sample += "\n\n[...]\n\n" + self.full_text[-1000:]

        prompt = f"""You are an expert document analyst. Provide a comprehensive summary of the following document.

DOCUMENT TEXT:
{sample}

Provide a structured summary including:
1. **Overview** – What is this document about?
2. **Key Topics** – Main subjects and themes covered
3. **Important Findings / Points** – Critical information, data, or conclusions
4. **Conclusions** – What does the document conclude or recommend?

SUMMARY:"""

        return self.llm.invoke(prompt).strip()

    @property
    def is_loaded(self) -> bool:
        return bool(self.chunks)

    @property
    def stats(self) -> dict:
        return {
            "doc_name"   : self.doc_name,
            "chunks"     : len(self.chunks),
            "indexed"    : self.index.ntotal,
            "chars"      : len(self.full_text),
            "model"      : OLLAMA_MODEL,
            "embed_model": EMBED_MODEL,
        }
