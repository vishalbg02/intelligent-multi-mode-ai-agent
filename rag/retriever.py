"""
Retriever.

Queries the persisted Chroma collection and returns the top-K most relevant
chunks for a given user question.
"""

from __future__ import annotations

from .ingest import get_collection

TOP_K = 3


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    """Return up to `k` chunk dicts ordered by similarity.

    Each item: `{"text", "source", "chunk", "score"}`.
    `score` is a similarity in [0, 1] (1 = identical, derived from cosine
    distance). Returns `[]` if the index is empty or the query is blank.
    """
    if not query or not query.strip():
        return []

    collection = get_collection()
    try:
        # Don't ask for more than the collection holds.
        n = max(1, min(k, collection.count()))
    except Exception:
        n = k
    if n == 0:
        return []

    try:
        res = collection.query(
            query_texts=[query.strip()],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    out: list[dict] = []
    for text, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        # Cosine distance → similarity, clamped.
        score = max(0.0, min(1.0, 1.0 - float(dist)))
        out.append({
            "text": text or "",
            "source": meta.get("source", "unknown"),
            "chunk": meta.get("chunk", -1),
            "score": score,
        })
    return out


def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """Render retrieved chunks as a structured context block for the LLM."""
    if not chunks:
        return "(no relevant document chunks found)"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] Source: {c['source']} (chunk #{c['chunk']}, "
            f"similarity {c['score']:.2f})\n{c['text']}"
        )
    return "\n\n".join(blocks)
