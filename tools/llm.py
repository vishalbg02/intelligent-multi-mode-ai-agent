"""
Groq LLM wrapper.

Thin adapter around `langchain-groq` that the rest of the app uses to talk to
the model. Keeps the Streamlit layer free of LLM-vendor details.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from utils.helpers import require_env

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.4

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Provide accurate, concise, and professional answers. "
    "If you do not know something, say so honestly."
)

RAG_SYSTEM_PROMPT = """You are answering questions using enterprise documents.

You will be given DOCUMENT CONTEXT (numbered chunks [1], [2], …) and a USER
QUESTION.

Rules:
  • Use ONLY the retrieved document content. Do not invent information.
  • If the answer is not present in the context, clearly state that the
    documents don't cover it — do not guess.
  • Cite the source document(s) inline as [1], [2], … matching the chunk
    numbers.
  • Be concise but complete. Quote short phrases when they make the answer
    crisper.

Respond using exactly this Markdown structure:

**Answer:**
<direct answer, with [n] citations>

**Supporting Excerpts:**
- "<short quote or paraphrase>" — [n]
- "<short quote or paraphrase>" — [n]

**Sources Used:** [1], [2], …
"""

WEB_RESEARCH_SYSTEM_PROMPT = """You are a senior research analyst.

You will be given a USER QUESTION and a set of SEARCH RESULTS labelled
`SOURCE 1`, `SOURCE 2`, … with per-source Authority and Freshness scores
(both /10).

Produce a structured research report — NOT a chat reply.

Rules:
  • Synthesize across all sources. Higher-Authority sources outweigh lower ones.
  • If sources disagree, surface the disagreement explicitly under
    "Conflicting Views".
  • Treat a fact as verified only when it appears in 2+ independent sources.
  • Never invent figures. If only one source mentions a number, attribute it.
  • Cite inline as [1], [2], … matching the SOURCE numbers.
  • Use the Authority / Freshness scores to weight your Confidence.

Respond using EXACTLY this Markdown structure:

**Overview**
<2–4 sentences framing the topic>

**Key Findings**
- Finding 1, cited [n]
- Finding 2, cited [n]
- Finding 3, cited [n]
- Finding 4, cited [n]

**Supporting Details**
<2–3 short paragraphs of depth, each with inline [n] citations>

**Conflicting Views** *(omit this section if sources agree)*
- View A — [n]
- View B — [n]

**Confidence:** High | Medium | Low — <one short reason>

**Sources Used:** [1], [2], …
"""

WEB_SYSTEM_PROMPT = """You are a web research assistant.

You will be given a USER QUESTION and a set of SEARCH RESULTS labelled
`SOURCE 1`, `SOURCE 2`, … Each source has a Title, Summary, and URL.

Your job:
  • Synthesize across multiple sources — never paraphrase a single one.
  • Lead with a direct answer.
  • Then give supporting details.
  • State your confidence (High / Medium / Low) based on how consistent and
    fresh the sources look. Disagreement or stale-looking data → Low.
  • Cite sources inline as [1], [2], … matching the SOURCE numbers.
  • If information is incomplete or stale, say so honestly — but still give
    the best answer you can from what's available.
  • Never reply with "I cannot find information" unless the sources truly
    contain nothing useful.
  • Be concise but informative. No filler. No "Based on the search results…".

Respond using exactly this Markdown structure:

**Answer:**
<one to three sentences with the direct answer, with inline [n] citations>

**Key Details:**
- <bullet 1, with [n] citations>
- <bullet 2, with [n] citations>
- <bullet 3, with [n] citations>

**Confidence:** High | Medium | Low — <one short reason>

**Sources Used:** [1], [2], [3]
"""


@lru_cache(maxsize=4)
def _get_client(model: str, temperature: float) -> ChatGroq:
    """Return a cached ChatGroq client. Raises if GROQ_API_KEY is missing."""
    api_key = require_env("GROQ_API_KEY")
    return ChatGroq(model=model, temperature=temperature, api_key=api_key)


def _to_lc_messages(
    history: Iterable[dict], system_prompt: str
) -> list[BaseMessage]:
    """Convert `{role, content}` dicts into LangChain message objects."""
    messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def generate_response(
    history: list[dict],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """Send `history` to Groq and return the assistant's reply text.

    `history` is the full conversation as a list of `{"role", "content"}` dicts,
    with the latest user turn already appended.
    """
    client = _get_client(model, temperature)
    messages = _to_lc_messages(history, system_prompt)
    response = client.invoke(messages)
    text = (response.content or "").strip()
    if not text:
        raise RuntimeError("Groq returned an empty response.")
    return text


def generate_with_context(
    history: list[dict],
    *,
    context_block: str,
    context_label: str = "SEARCH RESULTS",
    system_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """Same as `generate_response` but injects a labelled context block
    immediately before the latest user turn, so the model grounds its answer
    on the provided context (e.g. web search results)."""
    if not history or history[-1].get("role") != "user":
        return generate_response(
            history,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
        )

    augmented = list(history[:-1])
    last_user = history[-1]
    augmented.append({
        "role": "user",
        "content": (
            f"{context_label}:\n{context_block}\n\n"
            f"USER QUESTION:\n{last_user['content']}"
        ),
    })
    return generate_response(
        augmented,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
    )
