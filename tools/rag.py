"""
RAG tool.

Thin façade that combines the retriever with the LLM. Used by the orchestrator
/ UI when the router classifies a query as RAG.
"""

from __future__ import annotations

from rag.retriever import format_chunks_for_prompt, retrieve
from tools.llm import RAG_SYSTEM_PROMPT, generate_with_context


def rag_answer(query: str, history: list[dict] | None = None, k: int = 3) -> dict:
    """Run the full retrieval-augmented answer pipeline.

    Returns:
        {
            "answer":  str,
            "chunks":  list[dict],   # the retrieved chunks
            "sources": list[str],    # distinct source filenames used
        }
    Never raises — surfaces errors inside `answer`.
    """
    chunks = retrieve(query, k=k)
    sources: list[str] = []
    for c in chunks:
        s = c.get("source")
        if s and s not in sources:
            sources.append(s)

    history = list(history or [])
    if not history or history[-1].get("role") != "user":
        history.append({"role": "user", "content": query})

    if not chunks:
        return {
            "answer": (
                "I couldn't find anything relevant in the uploaded documents. "
                "Try rephrasing the question, or upload a document that covers this topic."
            ),
            "chunks": [],
            "sources": [],
        }

    try:
        answer = generate_with_context(
            history,
            context_block=format_chunks_for_prompt(chunks),
            context_label="DOCUMENT CONTEXT",
            system_prompt=RAG_SYSTEM_PROMPT,
        )
    except Exception as e:
        answer = (
            "⚠️ Couldn't generate a grounded answer right now. "
            f"*Details:* `{type(e).__name__}: {e}`"
        )

    return {"answer": answer, "chunks": chunks, "sources": sources}
