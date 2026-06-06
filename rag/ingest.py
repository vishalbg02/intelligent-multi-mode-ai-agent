"""
Document ingestion.

Reads PDFs, splits them into chunks, embeds the chunks with a local
`sentence-transformers` model, and writes them into a persistent ChromaDB
collection under `vectorstore/`.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
from typing import Iterable

# Silence the noisy `Failed to send telemetry event …` warnings produced by
# chromadb's telemetry shim — we disable telemetry below anyway.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _name in (
    "chromadb",
    "chromadb.telemetry",
    "chromadb.telemetry.product",
    "chromadb.telemetry.product.posthog",
):
    logging.getLogger(_name).setLevel(logging.CRITICAL)

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PERSIST_DIR = "vectorstore"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Cached singletons — building these is slow (model download / load).
_client = None
_embedder = None
_collection = None
_splitter = None


def _get_client() -> "chromadb.api.ClientAPI":
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
    return _client


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    return _embedder


def _build_collection():
    return _get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )


def get_collection():
    """Return (and cache) the persistent Chroma collection.

    Self-heals if the cached handle has become stale (e.g. after a previous
    `delete_collection` left an internal Chroma cache pointing at a UUID that
    no longer exists). We verify the handle with a tiny `count()` call before
    handing it out; on failure we drop both the collection and client caches
    and rebuild from scratch.
    """
    global _collection, _client
    if _collection is not None:
        try:
            _collection.count()
            return _collection
        except Exception:
            _collection = None
            _client = None  # force a fresh PersistentClient too
    _collection = _build_collection()
    return _collection


def _get_splitter() -> RecursiveCharacterTextSplitter:
    global _splitter
    if _splitter is None:
        _splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    return _splitter


# ---------------------------------------------------------------------------
# Loading & extraction
# ---------------------------------------------------------------------------

def _read_pdf(file_bytes: bytes) -> str:
    """Return the full plain-text content of a PDF file as a single string."""
    reader = PdfReader(io.BytesIO(file_bytes))
    parts: list[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            parts.append(txt)
    return "\n\n".join(parts)


def _doc_id(source: str) -> str:
    """Stable per-document id used to namespace chunk IDs and avoid duplicates."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_pdf(file_bytes: bytes, source_name: str) -> dict:
    """Ingest one PDF into the vector store.

    Returns a small status dict:
        {"source", "pages_with_text", "chunks", "skipped": bool, "error": str|None}
    """
    result = {
        "source": source_name,
        "pages_with_text": 0,
        "chunks": 0,
        "skipped": False,
        "error": None,
    }

    try:
        text = _read_pdf(file_bytes)
    except Exception as e:
        result["error"] = f"Could not read PDF: {e}"
        return result

    if not text.strip():
        result["error"] = "PDF contained no extractable text (scanned image?)."
        return result

    chunks = _get_splitter().split_text(text)
    if not chunks:
        result["error"] = "No chunks produced after splitting."
        return result

    collection = get_collection()
    doc_id = _doc_id(source_name)

    # Replace any existing chunks for this source so re-uploads don't duplicate.
    try:
        collection.delete(where={"source": source_name})
    except Exception:
        pass  # nothing to delete is fine

    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_name, "chunk": i} for i in range(len(chunks))]

    collection.add(ids=ids, documents=chunks, metadatas=metadatas)

    result["pages_with_text"] = text.count("\n\n") + 1
    result["chunks"] = len(chunks)
    return result


def ingest_pdfs(files: Iterable[tuple[bytes, str]]) -> list[dict]:
    """Ingest multiple `(bytes, name)` PDFs. Returns one status dict each."""
    return [ingest_pdf(b, n) for b, n in files]


def ingest_text(text: str, source_name: str) -> dict:
    """Ingest pre-extracted text directly into the vector store.

    Used by the demo-dataset loader and by reindex operations that already
    hold the source text in memory.
    """
    result = {"source": source_name, "chunks": 0, "skipped": False, "error": None}
    if not text or not text.strip():
        result["error"] = "Empty text — nothing to ingest."
        return result

    chunks = _get_splitter().split_text(text)
    if not chunks:
        result["error"] = "No chunks produced after splitting."
        return result

    doc_id = _doc_id(source_name)
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_name, "chunk": i} for i in range(len(chunks))]

    # Try once; if the cached collection has gone stale (post clear-all,
    # cross-session reuse, etc.) force a rebuild and retry once.
    global _collection, _client
    for attempt in (1, 2):
        try:
            collection = get_collection()
            try:
                collection.delete(where={"source": source_name})
            except Exception:
                pass
            collection.add(ids=ids, documents=chunks, metadatas=metadatas)
            break
        except Exception as e:
            if attempt == 2:
                result["error"] = f"Vector store error: {e}"
                return result
            _collection = None
            _client = None
    result["chunks"] = len(chunks)
    return result


def extract_pdf_text(file_bytes: bytes) -> str:
    """Public PDF→text helper (used by the UI for previews / reindex)."""
    try:
        return _read_pdf(file_bytes)
    except Exception:
        return ""


def list_sources() -> list[str]:
    """Return distinct source filenames currently in the vector store."""
    try:
        data = get_collection().get(include=["metadatas"])
    except Exception:
        return []
    seen = []
    for m in data.get("metadatas") or []:
        s = (m or {}).get("source")
        if s and s not in seen:
            seen.append(s)
    return seen


def get_stats() -> dict:
    """Return `{documents, chunks}` for the current vector store."""
    try:
        coll = get_collection()
        chunks = coll.count()
        docs = len(list_sources())
    except Exception:
        chunks, docs = 0, 0
    return {"documents": docs, "chunks": chunks}


def source_chunk_counts() -> dict[str, int]:
    """Return `{source_name: chunk_count}` for everything in the store."""
    try:
        data = get_collection().get(include=["metadatas"])
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for m in data.get("metadatas") or []:
        s = (m or {}).get("source")
        if not s:
            continue
        counts[s] = counts.get(s, 0) + 1
    return counts


def delete_source(source_name: str) -> bool:
    """Remove every chunk for `source_name` from the vector store.

    Returns True if anything was deleted (or attempted), False on hard error.
    """
    if not source_name:
        return False
    try:
        get_collection().delete(where={"source": source_name})
        return True
    except Exception:
        return False


def clear_index() -> None:
    """Drop every chunk in the collection.

    Resets BOTH the cached client and collection — Chroma's PersistentClient
    holds an internal collection registry that can otherwise hand back a
    stale (deleted) handle on the next `get_or_create_collection`.
    """
    global _collection, _client
    try:
        _get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    _client = None
