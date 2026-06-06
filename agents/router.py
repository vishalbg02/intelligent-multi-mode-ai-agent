"""
Router agent.

Uses the Groq LLM to classify each user query into one of three modes:
    GENERAL  — answerable directly by the LLM.
    WEB      — needs current / real-time information.
    RAG      — needs internal / uploaded documents.

The router only *classifies*. Actual tool execution lives in later phases.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from tools.llm import _get_client  # reuse the cached ChatGroq client

VALID_MODES = ("GENERAL", "WEB", "RAG", "MEMORY")
FALLBACK_MODE = "GENERAL"

# Fast, cheap model for classification — we only need one token back.
ROUTER_MODEL = "llama-3.1-8b-instant"
ROUTER_TEMPERATURE = 0.0

ROUTER_SYSTEM_PROMPT = """You are a strict query classifier.

Classify the user's query into EXACTLY ONE of these FOUR categories:

MEMORY  — The query asks about the USER themselves — facts they have told
          the assistant earlier in this conversation (their name, location,
          preferences, identifiers, anything personal). Look for first-person
          possessives: "my", "I", "me".
          Examples: "What is my name?", "What is my favourite language?",
          "Where do I live?", "What was my room number?",
          "What did I tell you earlier?", "Do you remember my preferences?"
          NEVER classify these as RAG or WEB.

GENERAL — General knowledge, reasoning, coding, writing, or explanations the
          model can answer from its own training. No fresh facts needed.
          Examples: "What is AI?", "Explain Python", "Write a Java program",
          "What is machine learning?"

WEB     — The query needs current, real-time, or recent information from the
          internet (news, prices, scores, weather, today/yesterday, latest
          releases, anything time-sensitive).
          Examples: "Latest AI news", "Current Tesla stock price",
          "Who won yesterday's match?", "Recent technology trends"

RAG     — The query refers to internal, private, organisational, or uploaded
          documents (company policies, handbooks, onboarding, HR docs, the
          "uploaded" file, "our" policy).
          Examples: "What is the leave policy?", "Summarize the uploaded
          handbook", "Explain the onboarding process",
          "What does the HR document say?"

Rules:
- Respond with EXACTLY ONE WORD: MEMORY, GENERAL, WEB, or RAG.
- No punctuation. No explanation. No quotes. No code fences.
- A question containing "my", "I", or "me" about a personal attribute is
  MEMORY, never RAG.
- If unsure, choose GENERAL.
"""


def _normalise(raw: str) -> str:
    """Coerce the model's reply into one of VALID_MODES, else FALLBACK_MODE."""
    token = (raw or "").strip().upper()
    # The model occasionally adds punctuation or a trailing word — take the
    # first alpha token.
    for word in token.replace(".", " ").replace(",", " ").split():
        if word in VALID_MODES:
            return word
    return FALLBACK_MODE


def route_query(query: str) -> str:
    """Classify `query` and return one of MEMORY / GENERAL / WEB / RAG.

    Fast-path: if a memory-question regex matches, return MEMORY immediately
    without calling the LLM (zero latency, 100% reliable for the common
    "what is my X" shapes).

    Otherwise, fall through to the LLM classifier.
    Never raises — any error falls back to GENERAL so the chat keeps working.
    """
    if not query or not query.strip():
        return FALLBACK_MODE

    # Fast-path for personal-fact lookups. Importing here keeps the router
    # importable without Streamlit during isolated unit tests.
    try:
        from memory.user_memory import detect_memory_question
        if detect_memory_question(query):
            return "MEMORY"
    except Exception:
        pass

    try:
        client = _get_client(ROUTER_MODEL, ROUTER_TEMPERATURE)
        response = client.invoke([
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=query.strip()),
        ])
        return _normalise(response.content)
    except Exception:
        return FALLBACK_MODE
