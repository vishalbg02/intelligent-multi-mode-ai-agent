"""
Intelligent Multi-Mode Conversational AI Agent
UI rebuild — chat-first, ChatGPT / Claude / Perplexity inspired.
"""

from __future__ import annotations

import time
import uuid
from datetime import date, datetime, timedelta

import streamlit as st

from agents.router import FALLBACK_MODE, route_query
from assets.demo_dataset import DEMO_DOCS
from memory import user_memory as mem
from rag.ingest import (
    clear_index,
    delete_source,
    extract_pdf_text,
    get_stats,
    ingest_text,
    list_sources,
    source_chunk_counts,
)
from tools.llm import DEFAULT_SYSTEM_PROMPT, generate_response
from tools.rag import rag_answer
from tools.web_research import research as web_research
from tools.web_search import detect_intent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODE_LABELS = {
    "GENERAL": "🧠 GENERAL KNOWLEDGE",
    "WEB":     "🌐 WEB SEARCH",
    "RAG":     "📄 DOCUMENT RETRIEVAL",
    "MEMORY":  "💭 USER MEMORY",
}

MODE_COLORS = {
    "GENERAL": "#A78BFA",
    "WEB":     "#34D399",
    "RAG":     "#FBBF24",
    "MEMORY":  "#F472B6",
}

PIPELINES = {
    "GENERAL": ["User", "LLM"],
    "WEB":     ["User", "Router", "Web Search", "LLM"],
    "RAG":     ["User", "Router", "Retriever", "LLM"],
    "MEMORY":  ["User", "Router", "Memory Store"],
}

SUGGESTIONS = [
    ("🧠", "Explain it simply", "What is Artificial Intelligence?"),
    ("🌐", "Get the latest",    "Latest AI news today"),
    ("📄", "Query my docs",     "What is the leave policy?"),
    ("💭", "Test memory",       "My favourite language is Java."),
]

WEAK_RESULTS_THRESHOLD = 2

ARCHITECTURE_DIAGRAM = """```
User
 ↓
Router (Groq · llama-3.1-8b-instant)
 ↓
 ├── GENERAL → Llama 3.3 70B
 ├── WEB     → DuckDuckGo (ranked) → Llama 3.3 70B
 └── RAG     → ChromaDB (bge-small) → Llama 3.3 70B
```"""

# ---------------------------------------------------------------------------
# Premium styling — ChatGPT / Claude / Perplexity vibe
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
/* ───────────────────────── LAYOUT ───────────────────────── */
.main .block-container {
    padding-top: 1.25rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
    padding-bottom: 9rem;
    max-width: 860px;
}

/* Hide Streamlit's "Running…" / "Press R to rerun" status overlay only —
   keep the top-right toolbar (Deploy / Clear cache / ⋮) visible. */

/* ───────────────── CHAT MESSAGES (Claude/ChatGPT) ───────────────── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 18px 0 !important;
    margin: 0 !important;
    gap: 14px !important;
}
[data-testid="stChatMessage"] + [data-testid="stChatMessage"] {
    border-top: 1px solid rgba(255,255,255,0.05);
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    overflow-wrap: anywhere;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.65;
    font-size: 0.97rem;
    margin-bottom: 0.6rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child {
    margin-bottom: 0;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
    margin: 0.4rem 0 0.8rem 0;
    padding-left: 1.4rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
    line-height: 1.6;
    margin-bottom: 0.2rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code {
    background: rgba(124,92,255,0.12);
    padding: 1px 6px; border-radius: 4px;
    font-size: 0.88em;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] pre {
    background: #0c0f16; border: 1px solid #232a38;
    border-radius: 10px; padding: 14px;
    overflow-x: auto;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] hr {
    border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 1rem 0;
}

/* ───────────────── AVATARS ───────────────── */
[data-testid="stChatMessageAvatarUser"] svg,
[data-testid="stChatMessageAvatarAssistant"] svg { display: none; }
[data-testid="stChatMessageAvatarUser"] {
    background: linear-gradient(135deg, #7C5CFF, #5B3FE0) !important;
    width: 32px; height: 32px;
    display: flex !important; align-items: center; justify-content: center;
}
[data-testid="stChatMessageAvatarUser"]::after {
    content: "U"; color: white; font-weight: 600; font-size: 0.85rem;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #1f2533, #2a3140) !important;
    border: 1px solid #2a3140;
    width: 32px; height: 32px;
    display: flex !important; align-items: center; justify-content: center;
}
[data-testid="stChatMessageAvatarAssistant"]::after {
    content: "✦"; color: #A78BFA; font-size: 1rem;
}

/* ───────────────── MODE BADGE ───────────────── */
.mode-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 11px; border-radius: 999px;
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

/* ───────────────── PIPELINE TRACE ───────────────── */
.pipeline {
    color: #6b7280;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.74rem; margin-top: 14px; line-height: 1.8;
}
.pipeline .step {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    padding: 2px 8px; border-radius: 6px; margin: 0 2px;
    color: #d1d5db; display: inline-block;
}

/* ───────────────── SOURCE CARDS ───────────────── */
.src-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
    gap: 10px;
    margin-top: 14px;
    margin-bottom: 4px;
}
.src-card {
    background: #161A23;
    border: 1px solid #232a38;
    border-radius: 12px;
    padding: 12px 14px;
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    text-decoration: none !important;
    color: inherit !important;
    display: block;
    min-height: 96px;
}
.src-card:hover {
    background: #1c2230;
    border-color: #7C5CFF55;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(0,0,0,0.35);
}
.src-card .src-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 20px; height: 20px;
    background: rgba(124,92,255,0.18);
    color: #A78BFA;
    border-radius: 6px;
    font-size: 0.7rem; font-weight: 700;
    margin-right: 8px;
}
.src-card .src-domain {
    color: #A78BFA; font-size: 0.72rem;
    text-transform: lowercase; font-weight: 500;
    margin-bottom: 6px;
    display: flex; align-items: center;
}
.src-card .src-title {
    color: #E6E6E6; font-size: 0.88rem; font-weight: 600;
    line-height: 1.4;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 6px;
    word-break: break-word;
}
.src-card .src-snippet {
    color: #9aa3b2; font-size: 0.78rem; line-height: 1.5;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
    overflow: hidden;
    word-break: break-word;
}
.src-card .src-meta {
    color: #6b7280; font-size: 0.68rem; margin-top: 8px;
    padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.04);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* ───────────────── WELCOME SCREEN ───────────────── */
.welcome {
    text-align: center;
    padding: 80px 16px 32px;
}
.welcome h1 {
    font-size: 2.1rem; font-weight: 600; margin: 0 0 10px;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #E6E6E6 0%, #A78BFA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.welcome .subtitle {
    color: #9aa3b2; font-size: 1.1rem; margin-bottom: 40px;
}

/* Suggestion chips (welcome screen) — scoped via the marker div */
div[data-testid="stHorizontalBlock"]:has(.suggestion-marker) {
    gap: 12px !important;
}
div[data-testid="stHorizontalBlock"]:has(.suggestion-marker) [data-testid="stButton"] button {
    background: #161A23;
    border: 1px solid #232a38;
    border-radius: 14px;
    padding: 18px 16px;
    height: auto; min-height: 84px;
    text-align: left;
    font-size: 0.88rem;
    line-height: 1.45;
    transition: all 0.15s ease;
    white-space: normal;
    width: 100%;
    color: #D1D5DB;
}
div[data-testid="stHorizontalBlock"]:has(.suggestion-marker) [data-testid="stButton"] button:hover {
    background: #1c2230;
    border-color: #7C5CFF66;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(0,0,0,0.3);
}

/* ───────────────── SIDEBAR ───────────────── */
section[data-testid="stSidebar"] {
    background: #0a0d14;
    border-right: 1px solid #1a1f2e;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem;
}
section[data-testid="stSidebar"] .stTabs [data-baseweb="tab-list"] {
    gap: 2px;
    padding: 2px;
    background: rgba(255,255,255,0.03);
    border-radius: 10px;
    margin-bottom: 12px;
}
section[data-testid="stSidebar"] .stTabs [data-baseweb="tab"] {
    padding: 6px 10px;
    font-size: 0.82rem;
    font-weight: 500;
    border-radius: 8px;
    color: #9aa3b2;
}
section[data-testid="stSidebar"] .stTabs [aria-selected="true"] {
    background: rgba(124,92,255,0.18);
    color: #E6E6E6 !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button {
    border-radius: 8px;
    font-weight: 500;
}
section[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: rgba(255,255,255,0.025);
    padding: 8px 10px;
    border-radius: 8px;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 10px !important;
    border-color: #1f2533 !important;
}
.chat-group-label {
    color: #6b7280; font-size: 0.68rem;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin: 16px 4px 8px; font-weight: 600;
}

/* ───────────────── CHAT INPUT ───────────────── */
[data-testid="stChatInput"] {
    border-radius: 16px !important;
    border: 1px solid #2a3140 !important;
    background: #161A23 !important;
    box-shadow: 0 -4px 30px rgba(0,0,0,0.4);
}
[data-testid="stChatInput"]:focus-within {
    border-color: #7C5CFF !important;
    box-shadow: 0 0 0 1px #7C5CFF, 0 -4px 30px rgba(0,0,0,0.4);
}
[data-testid="stChatInput"] textarea {
    font-size: 0.95rem !important;
    padding: 14px 16px !important;
}

/* ───────────────── HEALTH DOTS ───────────────── */
.health-dot {
    display: inline-block; width: 8px; height: 8px;
    border-radius: 50%; margin-right: 8px; vertical-align: middle;
}
.health-ok   { background: #34D399; box-shadow: 0 0 6px #34D399; }
.health-warn { background: #F59E0B; box-shadow: 0 0 6px #F59E0B; }

/* ───────────────── CHAT HEADER STRIP ───────────────── */
.chat-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 4px 4px 14px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 4px;
    gap: 12px;
}
.chat-header .title {
    font-size: 1rem; font-weight: 600; color: #E6E6E6;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    flex: 1; min-width: 0;
}
.chat-header .meta {
    color: #6b7280; font-size: 0.78rem; white-space: nowrap;
    flex-shrink: 0;
}

/* ───────────────── EXPANDERS ───────────────── */
[data-testid="stExpander"] {
    border: 1px solid #1f2533 !important;
    border-radius: 10px !important;
    background: rgba(255,255,255,0.015);
    margin-top: 8px;
}
[data-testid="stExpander"] summary { font-size: 0.85rem; }

/* ───────────────── STATUS WIDGET ───────────────── */
[data-testid="stStatusWidget"] { border-radius: 10px !important; }

/* ───────────────── RESPONSIVE BREAKPOINTS ───────────────── */
@media (max-width: 1024px) {
    .main .block-container { max-width: 100%; }
}
@media (max-width: 768px) {
    .main .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
        padding-top: 0.5rem;
    }
    .src-grid { grid-template-columns: 1fr; gap: 8px; }
    .welcome { padding: 40px 8px 24px; }
    .welcome h1 { font-size: 1.55rem; }
    .welcome .subtitle { font-size: 0.95rem; margin-bottom: 24px; }
    div[data-testid="stHorizontalBlock"]:has(.suggestion-marker) {
        flex-direction: column !important;
    }
    div[data-testid="stHorizontalBlock"]:has(.suggestion-marker) [data-testid="column"] {
        width: 100% !important; min-width: 100% !important; flex: 1 1 100% !important;
    }
    .chat-header { flex-direction: column; align-items: flex-start; gap: 4px; }
    .chat-header .title { white-space: normal; }
    [data-testid="stChatMessage"] { padding: 14px 0 !important; gap: 10px !important; }
}
@media (max-width: 480px) {
    .welcome h1 { font-size: 1.35rem; }
    .src-card { min-height: 0; padding: 10px 12px; }
}
</style>
"""


def _mode_badge_html(mode: str) -> str:
    color = MODE_COLORS.get(mode, "#A78BFA")
    label = MODE_LABELS.get(mode, mode)
    return (
        f'<div class="mode-badge" style="background:{color}1a; color:{color}; '
        f'border:1px solid {color}40;">{label}</div>'
    )


# ---------------------------------------------------------------------------
# Multi-chat state
# ---------------------------------------------------------------------------

def _new_chat(title: str = "New chat") -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "title": title,
        "created": datetime.now().isoformat(),
        "messages": [],
        "metrics": {"GENERAL": 0, "WEB": 0, "RAG": 0},
        "current_mode": FALLBACK_MODE,
    }


def init_state() -> None:
    ss = st.session_state
    if "chats" not in ss:
        first = _new_chat()
        ss.chats = {first["id"]: first}
        ss.chat_order = [first["id"]]
        ss.active_chat_id = first["id"]

    ss.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
    ss.setdefault("doc_meta", {})
    ss.setdefault("activity", [])
    ss.setdefault("demo_mode", True)
    ss.setdefault("pending_query", None)
    ss.setdefault("confirm_clear_kb", False)
    ss.setdefault("last_indexed_at", None)
    ss.setdefault("renaming_chat", None)
    ss.setdefault("preview_doc", None)

    # Reconcile session metadata with persisted Chroma.
    persisted = set(list_sources())
    for name in persisted:
        ss.doc_meta.setdefault(name, {
            "indexed_at": "—", "chunks": 0, "size_kb": 0, "text": "",
        })
    counts = source_chunk_counts()
    for name, meta in ss.doc_meta.items():
        meta["chunks"] = counts.get(name, meta.get("chunks", 0))
    for name in list(ss.doc_meta.keys()):
        if name not in persisted:
            ss.doc_meta.pop(name, None)


def current_chat() -> dict:
    return st.session_state.chats[st.session_state.active_chat_id]


def log_activity(text: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.activity.insert(0, f"`{stamp}` {text}")
    st.session_state.activity = st.session_state.activity[:25]


def _auto_title(text: str) -> str:
    text = text.strip().replace("\n", " ")
    return (text[:42] + "…") if len(text) > 44 else text


def _bucket_for(chat: dict) -> str:
    """Return 'Today' / 'Yesterday' / 'Older' for sidebar grouping."""
    try:
        d = datetime.fromisoformat(chat["created"]).date()
    except Exception:
        return "Older"
    today = date.today()
    if d == today:
        return "Today"
    if d == today - timedelta(days=1):
        return "Yesterday"
    return "Older"


# ---------------------------------------------------------------------------
# Document management
# ---------------------------------------------------------------------------

def _add_indexed_doc(name: str, text: str, size_kb: float, chunks: int) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    st.session_state.doc_meta[name] = {
        "indexed_at": now,
        "chunks": chunks,
        "size_kb": size_kb,
        "text": text,
        "preview": text[:600] + ("…" if len(text) > 600 else ""),
    }
    st.session_state.last_indexed_at = now


def _handle_uploads(uploaded_files) -> None:
    if not uploaded_files:
        return
    new_files = [f for f in uploaded_files if f.name not in st.session_state.doc_meta]
    if not new_files:
        return
    with st.status("📄 Processing documents...", expanded=True) as status:
        for f in new_files:
            st.write(f"• Reading **{f.name}**...")
            data = f.read()
            text = extract_pdf_text(data)
            if not text.strip():
                st.error(f"{f.name}: no extractable text (scanned image?).")
                log_activity(f"❌ Failed to index **{f.name}**")
                continue
            status.update(label="🧠 Generating embeddings...")
            r = ingest_text(text, f.name)
            if r["error"]:
                st.error(f"{f.name}: {r['error']}")
                continue
            _add_indexed_doc(f.name, text, round(len(data) / 1024, 1), r["chunks"])
            st.success(f"{f.name} → {r['chunks']} chunk(s) indexed")
            log_activity(f"📄 Document indexed: **{f.name}** ({r['chunks']} chunks)")
        status.update(label="✅ Documents ready", state="complete")


def _handle_delete(name: str) -> None:
    ok = delete_source(name)
    st.session_state.doc_meta.pop(name, None)
    log_activity(
        f"🗑️ Document deleted: **{name}**" if ok else f"⚠️ Delete failed: **{name}**"
    )


def _handle_reindex(name: str) -> None:
    meta = st.session_state.doc_meta.get(name)
    if not meta or not meta.get("text"):
        log_activity(f"⚠️ Cannot reindex **{name}** — source text not in memory")
        return
    r = ingest_text(meta["text"], name)
    if r["error"]:
        log_activity(f"⚠️ Reindex failed: **{name}**")
        return
    meta["chunks"] = r["chunks"]
    meta["indexed_at"] = datetime.now().strftime("%H:%M:%S")
    st.session_state.last_indexed_at = meta["indexed_at"]
    log_activity(f"♻️ Reindexed **{name}** ({r['chunks']} chunks)")


def _handle_clear_all() -> None:
    clear_index()
    st.session_state.doc_meta = {}
    st.session_state.last_indexed_at = None
    st.session_state.confirm_clear_kb = False
    log_activity("🧹 Knowledge base cleared")


def _load_demo_dataset() -> None:
    with st.status("🚀 Loading demo dataset...", expanded=True) as status:
        for name, text in DEMO_DOCS:
            st.write(f"• Indexing **{name}**...")
            r = ingest_text(text, name)
            if r["error"]:
                st.error(f"{name}: {r['error']}")
                continue
            _add_indexed_doc(name, text, round(len(text.encode()) / 1024, 1),
                             r["chunks"])
            log_activity(f"🚀 Demo doc indexed: **{name}** ({r['chunks']} chunks)")
        status.update(label="✅ Demo dataset ready", state="complete")


# ---------------------------------------------------------------------------
# Chat management
# ---------------------------------------------------------------------------

def _switch_chat(chat_id: str) -> None:
    if chat_id in st.session_state.chats:
        st.session_state.active_chat_id = chat_id


def _create_chat() -> None:
    chat = _new_chat()
    st.session_state.chats[chat["id"]] = chat
    st.session_state.chat_order.insert(0, chat["id"])
    st.session_state.active_chat_id = chat["id"]
    log_activity(f"➕ New chat (`{chat['id']}`)")


def _delete_chat(chat_id: str) -> None:
    if chat_id not in st.session_state.chats:
        return
    title = st.session_state.chats[chat_id]["title"]
    st.session_state.chats.pop(chat_id, None)
    st.session_state.chat_order = [c for c in st.session_state.chat_order if c != chat_id]
    if not st.session_state.chats:
        _create_chat()
    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = st.session_state.chat_order[0]
    log_activity(f"🗑️ Chat deleted: **{title}**")


def _duplicate_chat(chat_id: str) -> None:
    src = st.session_state.chats.get(chat_id)
    if not src:
        return
    copy = _new_chat(title=src["title"] + " (copy)")
    copy["messages"] = [dict(m) for m in src["messages"]]
    copy["metrics"] = dict(src["metrics"])
    copy["current_mode"] = src["current_mode"]
    st.session_state.chats[copy["id"]] = copy
    st.session_state.chat_order.insert(0, copy["id"])
    st.session_state.active_chat_id = copy["id"]


def _rename_chat(chat_id: str, new_title: str) -> None:
    chat = st.session_state.chats.get(chat_id)
    if chat and new_title.strip():
        chat["title"] = new_title.strip()[:60]


def _clear_current_chat() -> None:
    chat = current_chat()
    chat["messages"] = []
    chat["metrics"] = {"GENERAL": 0, "WEB": 0, "RAG": 0}
    chat["current_mode"] = FALLBACK_MODE


def _search_chats(needle: str) -> list[dict]:
    needle = needle.strip().lower()
    if not needle:
        return []
    hits = []
    for cid in st.session_state.chat_order:
        chat = st.session_state.chats.get(cid)
        if not chat:
            continue
        matches = [m for m in chat["messages"] if needle in m["content"].lower()]
        if matches:
            preview = matches[0]["content"].strip().replace("\n", " ")
            preview = (preview[:110] + "…") if len(preview) > 110 else preview
            hits.append({"id": cid, "title": chat["title"],
                         "count": len(matches), "preview": preview})
    return hits


# ---------------------------------------------------------------------------
# Sidebar — only 3 tabs: Chats / Knowledge / Settings
# ---------------------------------------------------------------------------

def _sidebar_chats() -> None:
    if st.button("➕ New chat", use_container_width=True, type="primary"):
        _create_chat()
        st.rerun()

    needle = st.text_input("Search", placeholder="🔍 Search conversations",
                           label_visibility="collapsed")
    if needle:
        results = _search_chats(needle)
        st.caption(f"{len(results)} match" if results else "No matches.")
        for h in results:
            with st.container(border=True):
                st.markdown(f"**{h['title']}**")
                st.caption(h["preview"])
                if st.button("Open", key=f"open_search_{h['id']}",
                             use_container_width=True):
                    _switch_chat(h["id"])
                    st.rerun()
        return  # don't show the grouped list while searching

    # Group chats by date bucket.
    buckets: dict[str, list[str]] = {"Today": [], "Yesterday": [], "Older": []}
    for cid in st.session_state.chat_order:
        chat = st.session_state.chats.get(cid)
        if chat:
            buckets[_bucket_for(chat)].append(cid)

    for label in ("Today", "Yesterday", "Older"):
        cids = buckets[label]
        if not cids:
            continue
        st.markdown(
            f'<div class="chat-group-label">{label}</div>',
            unsafe_allow_html=True,
        )
        for cid in cids:
            _render_chat_row(cid)


def _render_chat_row(cid: str) -> None:
    chat = st.session_state.chats[cid]
    active = (cid == st.session_state.active_chat_id)
    if st.session_state.renaming_chat == cid:
        new = st.text_input("Rename", value=chat["title"],
                            key=f"rename_{cid}", label_visibility="collapsed")
        c1, c2 = st.columns(2)
        if c1.button("Save", key=f"save_{cid}", use_container_width=True):
            _rename_chat(cid, new)
            st.session_state.renaming_chat = None
            st.rerun()
        if c2.button("Cancel", key=f"cancel_{cid}", use_container_width=True):
            st.session_state.renaming_chat = None
            st.rerun()
        return

    with st.container(border=True):
        title = chat["title"]
        if active:
            st.markdown(f"**▸ {title}**")
        else:
            st.markdown(title)
        msg_count = len(chat["messages"])
        st.caption(f"{msg_count} message{'s' if msg_count != 1 else ''}")
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Open", key=f"open_{cid}",
                     use_container_width=True, disabled=active):
            _switch_chat(cid)
            st.rerun()
        if c2.button("✏", key=f"ren_{cid}", use_container_width=True,
                     help="Rename"):
            st.session_state.renaming_chat = cid
            st.rerun()
        if c3.button("📋", key=f"dup_{cid}", use_container_width=True,
                     help="Duplicate"):
            _duplicate_chat(cid)
            st.rerun()
        if c4.button("🗑", key=f"delch_{cid}", use_container_width=True,
                     help="Delete"):
            _delete_chat(cid)
            st.rerun()


def _sidebar_memory_block() -> None:
    """🧠 User Memory dashboard."""
    st.markdown("### 💭 User Memory")
    store = mem.get_all()
    if not store:
        st.caption("No personal facts stored yet. Tell me about yourself in chat — "
                   "*\"my name is …\"*, *\"I live in …\"*.")
    else:
        for key in list(store.keys()):
            item = store[key]
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                col1.markdown(
                    f"**{mem.label_for(key)}**  \n"
                    f"<span style='color:#9aa3b2'>{item['value']}</span>",
                    unsafe_allow_html=True,
                )
                col1.caption(f"stored `{item.get('added_at','—')}`")
                if col2.button("🗑", key=f"memdel_{key}",
                               help="Forget this", use_container_width=True):
                    mem.forget_key(key)
                    log_activity(f"💭 Forgot **{mem.label_for(key)}**")
                    st.rerun()

        if st.button("Clear all memory", use_container_width=True):
            mem.clear_all()
            log_activity("💭 Cleared all user memory")
            st.rerun()


def _sidebar_knowledge() -> None:
    _sidebar_memory_block()
    st.divider()
    stats = get_stats()
    c1, c2 = st.columns(2)
    c1.metric("Documents", stats["documents"])
    c2.metric("Chunks", stats["chunks"])
    if st.session_state.last_indexed_at:
        st.caption(f"Last indexed `{st.session_state.last_indexed_at}`")

    if st.button("🚀 Load demo dataset", use_container_width=True):
        _load_demo_dataset()
        st.rerun()

    uploaded = st.file_uploader(
        "Upload PDF(s)", type=["pdf"], accept_multiple_files=True,
        key="pdf_uploader", label_visibility="collapsed",
    )
    _handle_uploads(uploaded)

    docs = sorted(st.session_state.doc_meta.keys())
    if not docs:
        st.info("Load the demo dataset or upload PDFs to enable retrieval.")
        return

    st.markdown('<div class="chat-group-label">Documents</div>',
                unsafe_allow_html=True)
    for name in docs:
        meta = st.session_state.doc_meta[name]
        with st.container(border=True):
            st.markdown(f"📄 **{name}**")
            st.caption(f"{meta.get('chunks', 0)} chunks · "
                       f"{meta.get('size_kb', 0)} KB · "
                       f"`{meta.get('indexed_at', '—')}`")
            c1, c2, c3 = st.columns(3)
            if c1.button("👁", key=f"view_{name}",
                         help="Preview", use_container_width=True):
                st.session_state.preview_doc = name
                st.rerun()
            if c2.button("♻", key=f"re_{name}",
                         help="Reindex", use_container_width=True):
                _handle_reindex(name)
                st.rerun()
            if c3.button("🗑", key=f"del_{name}",
                         help="Delete", use_container_width=True):
                _handle_delete(name)
                st.rerun()

    if not st.session_state.confirm_clear_kb:
        if st.button("Clear all documents", use_container_width=True):
            st.session_state.confirm_clear_kb = True
            st.rerun()
    else:
        st.warning("Remove every document?")
        c1, c2 = st.columns(2)
        if c1.button("Confirm", use_container_width=True, type="primary"):
            _handle_clear_all()
            st.rerun()
        if c2.button("Cancel", use_container_width=True):
            st.session_state.confirm_clear_kb = False
            st.rerun()


def _sidebar_settings() -> None:
    st.toggle("🛠️ Demo mode (show internals)", key="demo_mode")

    with st.expander("🩺 System health", expanded=True):
        components = [
            ("Router",     True),
            ("Web Search", True),
            ("RAG",        bool(st.session_state.doc_meta)),
            ("Memory",     True),
        ]
        for label, ok in components:
            dot = ('<span class="health-dot health-ok"></span>' if ok
                   else '<span class="health-dot health-warn"></span>')
            st.markdown(f"{dot}{label}", unsafe_allow_html=True)

    with st.expander("📊 Session metrics", expanded=False):
        m = current_chat()["metrics"]
        total = m["GENERAL"] + m["WEB"] + m["RAG"]
        st.metric("Total", total)
        c1, c2, c3 = st.columns(3)
        c1.metric("🧠", m["GENERAL"])
        c2.metric("🌐", m["WEB"])
        c3.metric("📄", m["RAG"])

    with st.expander("🏗️ Architecture", expanded=False):
        st.markdown(ARCHITECTURE_DIAGRAM)

    with st.expander("🕒 Recent activity", expanded=False):
        if st.session_state.activity:
            for line in st.session_state.activity[:10]:
                st.markdown(f"- {line}")
        else:
            st.caption("No activity yet.")

    with st.expander("⚙️ Advanced", expanded=False):
        st.session_state.system_prompt = st.text_area(
            "System prompt (GENERAL)",
            value=st.session_state.system_prompt, height=120,
        )

    st.download_button(
        "💾 Export current chat",
        data=_export_transcript(current_chat()),
        file_name=f"chat_{datetime.now():%Y%m%d_%H%M%S}.txt",
        mime="text/plain",
        use_container_width=True,
        disabled=not current_chat()["messages"],
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ✦ AI Agent")
        st.caption("General · Web · RAG")
        tabs = st.tabs(["💬 Chats", "📚 Knowledge", "⚙️ Settings"])
        with tabs[0]: _sidebar_chats()
        with tabs[1]: _sidebar_knowledge()
        with tabs[2]: _sidebar_settings()


# ---------------------------------------------------------------------------
# Welcome screen
# ---------------------------------------------------------------------------

def render_welcome() -> None:
    if current_chat()["messages"]:
        return

    st.markdown(
        '<div class="welcome">'
        '<h1>🤖 Intelligent Multi-Mode AI Agent</h1>'
        '<div class="subtitle">How can I help you today?</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Suggestion grid — marker div lets CSS scope styling to just this row.
    st.markdown('<div class="suggestion-marker"></div>', unsafe_allow_html=True)
    cols = st.columns(2, gap="small")
    for idx, (emoji, headline, prompt) in enumerate(SUGGESTIONS):
        with cols[idx % 2]:
            if st.button(f"{emoji}  **{headline}**\n\n{prompt}",
                         key=f"sugg_{idx}", use_container_width=True):
                st.session_state.pending_query = prompt
                st.rerun()


# ---------------------------------------------------------------------------
# Chat-area header
# ---------------------------------------------------------------------------

def render_chat_header() -> None:
    if not current_chat()["messages"]:
        return
    chat = current_chat()
    bucket = _bucket_for(chat)
    msg_count = len(chat["messages"])
    title = _escape(chat['title'])
    st.markdown(
        f'<div class="chat-header">'
        f'<div class="title">{title}</div>'
        f'<div class="meta">{bucket} · {msg_count} message{"s" if msg_count != 1 else ""}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Document preview overlay
# ---------------------------------------------------------------------------

def render_doc_preview() -> None:
    name = st.session_state.preview_doc
    if not name or name not in st.session_state.doc_meta:
        return
    meta = st.session_state.doc_meta[name]
    with st.expander(f"📄 Preview · {name}", expanded=True):
        st.caption(f"{meta.get('chunks', 0)} chunks · "
                   f"{meta.get('size_kb', 0)} KB")
        st.code(meta.get("preview") or meta.get("text", "")[:600],
                language="markdown")
        if st.button("Close", key="close_preview"):
            st.session_state.preview_doc = None
            st.rerun()


# ---------------------------------------------------------------------------
# Per-message visualisations
# ---------------------------------------------------------------------------

def render_pipeline(mode: str, elapsed: float | None = None) -> None:
    steps = PIPELINES.get(mode, PIPELINES["GENERAL"])
    chips = "".join(
        f'<span class="step">{s}</span>'
        + (' → ' if i < len(steps) - 1 else '')
        for i, s in enumerate(steps)
    )
    suffix = f" · ⏱ {elapsed:.1f}s" if elapsed is not None else ""
    st.markdown(
        f'<div class="pipeline">{chips}{suffix}</div>',
        unsafe_allow_html=True,
    )


def _escape(text: str) -> str:
    """Minimal HTML escape for user/web-supplied strings injected into cards."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_web_sources(sources: list[dict]) -> None:
    """Perplexity-style source cards in a responsive grid."""
    if not sources:
        return
    cards = []
    for i, s in enumerate(sources, start=1):
        title = _escape(s.get("title") or s.get("url") or "Untitled")
        url = _escape(s.get("url") or "")
        domain = _escape(s.get("domain") or "source")
        snippet = _escape((s.get("snippet") or "").strip())
        scores = s.get("scores") or {}
        meta = ""
        if scores:
            meta = (
                f'<div class="src-meta">'
                f'auth {scores.get("authority","?")}/10 · '
                f'fresh {scores.get("freshness","?")}/10 · '
                f'score {scores.get("final","?")}/100'
                f'</div>'
            )
        # IMPORTANT: keep every card on a single line — leading whitespace in
        # multi-line HTML makes Streamlit's markdown parser treat it as a
        # code block (even with unsafe_allow_html=True), and the raw markup
        # leaks into the UI.
        cards.append(
            f'<a href="{url}" target="_blank" class="src-card">'
            f'<div class="src-domain"><span class="src-num">{i}</span>{domain}</div>'
            f'<div class="src-title">{title}</div>'
            f'<div class="src-snippet">{snippet}</div>'
            f'{meta}'
            f'</a>'
        )
    st.markdown(
        f'<div class="src-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_doc_sources(sources: list[str]) -> None:
    if not sources:
        return
    cards = []
    for i, s in enumerate(sources, start=1):
        name = _escape(s)
        cards.append(
            f'<div class="src-card">'
            f'<div class="src-domain"><span class="src-num">{i}</span>document</div>'
            f'<div class="src-title">📄 {name}</div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="src-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_web_debug(debug: dict) -> None:
    if not debug or not st.session_state.demo_mode:
        return
    with st.expander("🛠️ Web search details", expanded=False):
        intent = debug.get("intent") or {}
        if intent:
            st.markdown(
                f"**Intent:** `{intent.get('intent','?')}`  ·  "
                f"freshness `{intent.get('freshness','?')}`  ·  "
                f"depth `{intent.get('depth','?')}`"
            )
        if debug.get("research_mode"):
            st.markdown("**Mode:** `RESEARCH` (extended pipeline)")
        variations = debug.get("variations") or []
        if variations:
            st.markdown("**Query variations:**")
            for v in variations:
                st.markdown(f"- `{v}`")
        st.markdown(
            f"**Raw hits:** {debug.get('raw_count', 0)}  ·  "
            f"**Kept:** {debug.get('count', 0)}"
        )
        conf = debug.get("confidence") or {}
        if conf:
            st.markdown(
                f"**Confidence:** `{conf.get('level','?')}`  ·  "
                f"avg authority `{conf.get('avg_authority','?')}/10`  ·  "
                f"avg score `{conf.get('avg_score','?')}/100`  ·  "
                f"{conf.get('distinct_domains','?')} distinct domain(s)"
            )
            st.caption(conf.get("reason", ""))
        ver = debug.get("verification") or {}
        if ver:
            st.markdown(
                f"**Cross-verification:** {ver.get('verified_count', 0)} sources "
                f"verified by ≥1 other domain "
                f"(agreement ratio `{ver.get('agreement_ratio', 0)}`)"
            )


def render_memory_debug(debug: dict) -> None:
    if not debug or not st.session_state.demo_mode:
        return
    with st.expander("🛠️ Memory lookup details", expanded=False):
        st.markdown(f"**Question:** `{debug.get('question', '')}`")
        match = debug.get("match")
        if match:
            st.markdown(
                f"**Match kind:** `{match['kind']}`  ·  "
                f"**Key:** `{match.get('key') or '—'}`"
            )
        else:
            st.markdown("**Match kind:** `(none — fell through to LLM with memory block)`")
        looked = debug.get("looked_up") or []
        if looked:
            st.markdown("**Memory retrieved:**")
            for k, v in looked:
                st.markdown(f"- `{k}` = **{v}**")
        st.markdown("**Source:** `User Memory Store`")


def render_rag_debug(debug: dict) -> None:
    if not debug or not st.session_state.demo_mode:
        return
    with st.expander("🛠️ Retrieval details", expanded=False):
        st.markdown(f"**Query:** `{debug.get('query', '')}`")
        st.markdown(f"**Chunks:** {debug.get('count', 0)}")
        for i, c in enumerate(debug.get("chunks") or [], start=1):
            preview = c["text"][:280] + ("…" if len(c["text"]) > 280 else "")
            st.markdown(
                f"**[{i}]** `{c['source']}` · chunk #{c['chunk']} · "
                f"similarity `{c['score']:.2f}`"
            )
            st.code(preview, language="markdown")


def render_router_decision(content: str, mode: str) -> None:
    if not st.session_state.demo_mode:
        return
    with st.expander("🔎 Router decision"):
        st.markdown(f"**Query:** {content}\n\n**Classification:** `{mode}`")


def render_history() -> None:
    for msg in current_chat()["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("mode"):
                st.markdown(_mode_badge_html(msg["mode"]),
                            unsafe_allow_html=True)
                if msg.get("forgot_keys"):
                    for k in msg["forgot_keys"]:
                        label = (mem.label_for(k)
                                 if k != "(nothing was stored)" else k)
                        st.info(f"💭 **Memory cleared:** {label}")
                if msg.get("new_facts"):
                    with st.container(border=True):
                        st.markdown("🧠 **Memory Updated**")
                        for k, v in msg["new_facts"]:
                            st.markdown(f"`{mem.label_for(k)}` = **{v}**")
            st.markdown(msg["content"])
            if msg["role"] == "user" and msg.get("mode"):
                render_router_decision(msg["content"], msg["mode"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    render_web_sources(msg["sources"])
                if msg.get("doc_sources"):
                    render_doc_sources(msg["doc_sources"])
                if msg.get("mode"):
                    render_pipeline(msg["mode"], msg.get("elapsed"))
                render_web_debug(msg.get("web_debug") or {})
                render_rag_debug(msg.get("rag_debug") or {})
                render_memory_debug(msg.get("memory_debug") or {})


# ---------------------------------------------------------------------------
# Answer paths
# ---------------------------------------------------------------------------

def _history_for_llm() -> list[dict]:
    return [{"role": m["role"], "content": m["content"]}
            for m in current_chat()["messages"]]


def _answer_general() -> str:
    # Inject any known user facts so even GENERAL replies are personalised.
    memory_block = mem.format_memory_block()
    system = st.session_state.system_prompt
    if memory_block:
        system = (
            f"{system}\n\n"
            f"You also have access to facts the user has previously shared:\n"
            f"{memory_block}\n"
            f"Use these naturally when relevant. Do not invent facts beyond them."
        )
    return generate_response(_history_for_llm(), system_prompt=system)


def _answer_with_memory(user_input: str) -> tuple[str, dict]:
    """Answer a MEMORY-route question.

    Strategy:
      1. Try the deterministic regex matcher — exact key lookups need no LLM.
      2. If the question is a generic "what do you know about me?", list all.
      3. If the user is also asking about docs / fresh info, fall through to
         the hybrid path (caller handles via `mode='MEMORY'` flag in debug).
    """
    debug = {
        "question": user_input,
        "match": None,
        "looked_up": [],
        "store_snapshot": mem.get_all(),
    }

    detection = mem.detect_memory_question(user_input)
    debug["match"] = detection

    if detection and detection["kind"] == "specific":
        key = detection["key"]
        value = mem.get_value(key)
        debug["looked_up"] = [(key, value)]
        if value:
            label = mem.label_for(key)
            return (
                f"**{label}:** {value}\n\n"
                f"_Retrieved from User Memory Store._",
                debug,
            )
        return (
            f"I don't have a `{mem.label_for(key)}` on record for you yet. "
            f"Tell me with a statement like *\"my {mem.label_for(key).lower()} is ...\"* "
            f"and I'll remember it.",
            debug,
        )

    if detection and detection["kind"] == "general":
        store = mem.get_all()
        debug["looked_up"] = [(k, v["value"]) for k, v in store.items()]
        if not store:
            return ("I don't have any personal facts about you yet. "
                    "Share something like *\"my name is …\"* to get started.",
                    debug)
        lines = ["Here's what I currently remember about you:"]
        for k, item in store.items():
            lines.append(f"- **{mem.label_for(k)}:** {item['value']}")
        lines.append("\n_Retrieved from User Memory Store._")
        return "\n".join(lines), debug

    # Fallback — the router said MEMORY but the regex matcher didn't catch
    # the question shape. Ask the LLM with the memory block injected.
    memory_block = mem.format_memory_block()
    if not memory_block:
        return ("I don't have any personal facts stored yet. Share something "
                "like *\"my name is …\"* and I'll remember it.", debug)
    system = (
        "You are answering using ONLY the user facts listed below. "
        "If the answer is not in those facts, say so honestly. "
        "Never invent personal details.\n\n"
        + memory_block
    )
    try:
        reply = generate_response(_history_for_llm(), system_prompt=system)
    except Exception as e:
        reply = f"⚠️ {type(e).__name__}: {e}"
    return reply + "\n\n_Retrieved from User Memory Store._", debug


def _answer_with_web(user_input: str) -> tuple[str, list[dict], dict]:
    """Run the full web-research pipeline and stream status to the user."""
    status_box = st.status("🧭 Detecting intent...", expanded=False)

    def _progress(msg: str) -> None:
        status_box.update(label=msg, state="running")

    intent_preview = detect_intent(user_input)
    research_mode = intent_preview["intent"] == "DEEP_INVESTIGATION"

    # Memory + Web hybrid: if the user said "weather where I live", the
    # synthesis LLM needs to know "I live in Bangalore". The search call
    # itself still uses the raw query.
    memory_block = mem.format_memory_block()
    history = _history_for_llm()
    if memory_block and history and history[-1].get("role") == "user":
        history = list(history[:-1]) + [{
            "role": "user",
            "content": f"{memory_block}\n\nQUESTION: {history[-1]['content']}",
        }]

    with status_box:
        result = web_research(user_input, history, progress=_progress)
    status_box.update(
        label=(f"✅ {len(result['sources'])} sources · "
               f"confidence {result['confidence']['level']}"
               + (" · research mode" if research_mode else "")),
        state="complete",
    )

    if not result["sources"]:
        with st.spinner("✨ Generating response..."):
            reply = _answer_general()
        debug = {
            "intent": result["intent"], "variations": result["variations"],
            "confidence": result["confidence"],
            "verification": result["verification"],
            "research_mode": result["research_mode"],
            "raw_count": result["raw_count"], "count": 0, "top": [],
        }
        return (
            f"_Search results were limited — answering from model knowledge._\n\n{reply}",
            [], debug,
        )

    debug = {
        "intent": result["intent"],
        "variations": result["variations"],
        "confidence": result["confidence"],
        "verification": result["verification"],
        "research_mode": result["research_mode"],
        "raw_count": result["raw_count"],
        "count": len(result["sources"]),
        "top": [f"{r['title']} — {r.get('domain') or r['url']}"
                for r in result["sources"][:3]],
    }
    return result["answer"], result["sources"], debug


def _answer_with_rag(user_input: str) -> tuple[str, list[str], dict]:
    if not st.session_state.doc_meta:
        with st.spinner("✨ Generating response..."):
            reply = _answer_general()
        return (
            "_No documents uploaded — answering from model knowledge. "
            "Use **🚀 Load demo dataset** or upload PDFs in the Knowledge tab._"
            f"\n\n{reply}",
            [],
            {"query": user_input, "count": 0, "chunks": []},
        )

    # Memory + RAG hybrid: prepend any known user facts to the question so the
    # LLM can resolve "what is my room number AND hostel curfew?" in one shot.
    memory_block = mem.format_memory_block()
    history = _history_for_llm()
    if memory_block and history and history[-1].get("role") == "user":
        history = list(history[:-1]) + [{
            "role": "user",
            "content": f"{memory_block}\n\nQUESTION: {history[-1]['content']}",
        }]

    with st.status("🔍 Retrieving context...", expanded=False) as status:
        with st.spinner("✨ Generating answer..."):
            result = rag_answer(user_input, history)
        status.update(
            label=f"📖 Used {len(result['chunks'])} chunk(s) from "
                  f"{len(result['sources'])} doc(s)",
            state="complete",
        )
    return result["answer"], result["sources"], {
        "query": user_input,
        "count": len(result["chunks"]),
        "chunks": result["chunks"],
        "memory_injected": bool(memory_block),
    }


# ---------------------------------------------------------------------------
# Turn handler
# ---------------------------------------------------------------------------

def _maybe_forget(user_input: str) -> list[str]:
    keys = mem.extract_forget(user_input)
    if not keys:
        return []
    if "__all__" in keys:
        all_keys = list(mem.get_all().keys())
        mem.clear_all()
        for k in all_keys:
            log_activity(f"💭 Forgot **{mem.label_for(k)}**")
        return all_keys or ["(nothing was stored)"]
    deleted: list[str] = []
    for k in keys:
        if mem.forget_key(k):
            deleted.append(k)
            log_activity(f"💭 Forgot **{mem.label_for(k)}**")
    return deleted


def _maybe_extract_and_store(user_input: str) -> list[tuple[str, str]]:
    facts = mem.extract_facts(user_input)
    changed = mem.store_facts(facts)
    for k, v in changed:
        log_activity(f"💭 Memory updated: **{mem.label_for(k)}** = {v}")
    return changed


def handle_user_turn(user_input: str) -> None:
    chat = current_chat()

    # --- Memory hooks (run BEFORE routing) ----------------------------------
    forgot_keys = _maybe_forget(user_input)
    new_facts = _maybe_extract_and_store(user_input) if not forgot_keys else []

    # --- Route --------------------------------------------------------------
    with st.status("🧠 Routing query...", expanded=False) as status:
        mode = route_query(user_input)
        status.update(label=f"🧠 Routed → {MODE_LABELS[mode]}", state="complete")
    chat["current_mode"] = mode
    chat["metrics"][mode] = chat["metrics"].get(mode, 0) + 1
    chat["messages"].append({"role": "user", "content": user_input, "mode": mode})

    if chat["title"] == "New chat":
        chat["title"] = _auto_title(user_input)

    with st.chat_message("user"):
        st.markdown(user_input)
        render_router_decision(user_input, mode)

    web_sources: list[dict] = []
    doc_sources: list[str] = []
    web_debug: dict = {}
    rag_debug: dict = {}
    memory_debug: dict = {}

    started = time.perf_counter()
    with st.chat_message("assistant"):
        st.markdown(_mode_badge_html(mode), unsafe_allow_html=True)

        # Show the "Memory Updated" / "Forgot" callouts at the top of the reply.
        if forgot_keys:
            for k in forgot_keys:
                label = mem.label_for(k) if k != "(nothing was stored)" else k
                st.info(f"💭 **Memory cleared:** {label}")
        if new_facts:
            with st.container(border=True):
                st.markdown("🧠 **Memory Updated**")
                for k, v in new_facts:
                    st.markdown(f"`{mem.label_for(k)}` = **{v}**")

        try:
            if mode == "MEMORY":
                with st.spinner("💭 Retrieving from memory..."):
                    reply, memory_debug = _answer_with_memory(user_input)
                log_activity("💭 MEMORY lookup")
            elif mode == "WEB":
                reply, web_sources, web_debug = _answer_with_web(user_input)
                log_activity(f"🌐 WEB search ({web_debug.get('count', 0)} hits)")
            elif mode == "RAG":
                reply, doc_sources, rag_debug = _answer_with_rag(user_input)
                log_activity(f"📄 RAG retrieval ({rag_debug.get('count', 0)} chunks)")
            else:
                # GENERAL — _answer_general already injects the memory block.
                if forgot_keys or new_facts:
                    # The user just stored/forgot something and didn't ask a
                    # question — give a short confirmation instead of an LLM
                    # call.
                    if new_facts and not user_input.strip().endswith("?"):
                        reply = "Got it — I'll remember that. Ask me anything."
                    elif forgot_keys:
                        reply = "Done — I've cleared that from memory."
                    else:
                        with st.spinner("✨ Generating response..."):
                            reply = _answer_general()
                else:
                    with st.spinner("✨ Generating response..."):
                        reply = _answer_general()
                log_activity("🧠 GENERAL answer")
        except RuntimeError as e:
            reply = f"⚠️ {e}"
            log_activity(f"⚠️ {type(e).__name__}")
        except Exception as e:
            reply = (
                "⚠️ Sorry, I couldn't generate a response right now. "
                f"Please try again.\n\n*Details:* `{type(e).__name__}: {e}`"
            )
            log_activity(f"⚠️ {type(e).__name__}")
        elapsed = time.perf_counter() - started

        st.markdown(reply)
        if web_sources:
            render_web_sources(web_sources)
        if doc_sources:
            render_doc_sources(doc_sources)
        render_pipeline(mode, elapsed)
        render_web_debug(web_debug)
        render_rag_debug(rag_debug)
        render_memory_debug(memory_debug)

    chat["messages"].append({
        "role": "assistant", "content": reply, "mode": mode, "elapsed": elapsed,
        "sources": web_sources, "doc_sources": doc_sources,
        "web_debug": web_debug, "rag_debug": rag_debug,
        "memory_debug": memory_debug,
        "new_facts": new_facts, "forgot_keys": forgot_keys,
    })


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _export_transcript(chat: dict) -> str:
    if not chat["messages"]:
        return ""
    lines = [
        f"Chat: {chat['title']}",
        f"Created: {chat.get('created', '—')}",
        f"Exported: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "=" * 60, "",
    ]
    for m in chat["messages"]:
        role = m["role"].upper()
        mode = f" [{m.get('mode')}]" if m.get("mode") else ""
        lines.append(f"--- {role}{mode} ---")
        lines.append(m["content"].strip())
        if m.get("sources"):
            lines.append("\nWeb sources:")
            for i, s in enumerate(m["sources"], start=1):
                lines.append(f"  [{i}] {s.get('title','')} — {s.get('url','')}")
        if m.get("doc_sources"):
            lines.append("\nDocument sources:")
            for i, s in enumerate(m["doc_sources"], start=1):
                lines.append(f"  [{i}] {s}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="AI Agent",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    render_sidebar()
    render_doc_preview()
    render_chat_header()
    render_welcome()
    render_history()

    pending = st.session_state.pending_query
    st.session_state.pending_query = None
    user_input = pending or st.chat_input("Message AI Agent…")
    if user_input:
        handle_user_turn(user_input)
        st.rerun()


if __name__ == "__main__":
    main()
