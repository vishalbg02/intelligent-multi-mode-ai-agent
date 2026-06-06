# 🤖 Intelligent Multi-Mode Conversational AI Agent

> An enterprise-grade conversational assistant that **dynamically routes each query** to the optimal knowledge source: the model itself, real-time web search, or a private document corpus.

---

## 🎯 Problem Statement

Modern AI assistants either:

- Rely on stale model knowledge (can't answer "current Bitcoin price"),
- Hallucinate when asked about live events,
- Or fail completely on private enterprise data ("what's our leave policy?").

Teams end up stitching together three separate tools — a general chatbot, a research assistant, and an enterprise document Q&A system — each with its own UI, latency, and prompt style.

## 💡 Solution Overview

A single conversational interface backed by an **LLM-based router** that classifies every query into one of three modes and dispatches it to a dedicated execution path:

| Mode | When | Backing tools |
|---|---|---|
| 🧠 **GENERAL** | Reasoning / coding / explanations | Groq Llama 3.3 70B |
| 🌐 **WEB** | Current / real-time / news / prices | DuckDuckGo + ranked synthesis |
| 📄 **RAG** | Internal / uploaded documents | ChromaDB + BGE embeddings |

The result is one chat box that feels like ChatGPT, but with citations, source cards, freshness, and grounded enterprise answers — all in a single 3-hour-buildable footprint.

---

## ✨ Key Features

- 🧠 **General Chat** — Groq Llama 3.3 70B with full conversation memory.
- 🌐 **Web Search** — DuckDuckGo + query enhancement (acronym expansion, ticker mapping, category detection) + relevance ranking + grounded synthesis with `[n]` citations and a Confidence line.
- 📄 **RAG** — PDF upload → chunking (1000/200) → local BGE-small embeddings → ChromaDB → top-3 retrieval → cited answer.
- 🧭 **Intelligent Routing** — separate fast `llama-3.1-8b-instant` classifier at `temperature=0` returns exactly one token: `GENERAL / WEB / RAG`.
- 🧠 **Session Memory** — full multi-turn context passed to every call.
- 💬 **Multi Chat** — ChatGPT-style chat list with create / rename / delete / duplicate / search.
- 📚 **Knowledge Base Management** — upload, preview, reindex, delete per document; clear-all with confirmation; live chunk counts & timestamps.
- 🚀 **Demo Dataset Loader** — one click to index a synthetic HR Policy, Employee Handbook, and Project Proposal — no PDFs required to demo RAG.
- 🩺 **System Health** — live status dots for Router / Web / RAG / Memory.
- 📊 **Dashboard** — per-chat metrics, recent activity feed, transcript export.
- 🛠️ **Demo Mode toggle** — show or hide router decisions, retrieval chunks, and debug panels with one switch.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U[User] --> R{Router<br/>llama-3.1-8b-instant<br/>T=0}
    R -- "GENERAL" --> L[LLM Synthesis<br/>llama-3.3-70b-versatile]
    R -- "WEB" --> Q[Query Enhancer]
    Q --> D[DuckDuckGo Search]
    D --> RK[Relevance Ranker]
    RK --> L
    R -- "RAG" --> RT[Retriever<br/>top-k=3]
    RT --> VS[(ChromaDB<br/>BAAI/bge-small-en-v1.5)]
    VS --> L
    L --> A[Answer + Citations + Execution Trace]
    A --> U
```

Routing is a single LLM call with a strict one-token output. Retrieval and embeddings happen locally — document data never leaves the machine.

---

## 🔄 System Workflow

### General Flow
```
User Query → Router → [GENERAL] → LLM → Reply
```
*Latency target: < 2.5 s*

### Web Flow
```
User Query
   → Router → [WEB]
   → Query Enhancer (category, ticker, freshness)
   → DuckDuckGo (top 10)
   → Ranker (overlap + title weight + freshness − thin penalty)
   → Top 5 structured "SOURCE n" blocks
   → LLM synthesis (Answer / Key Details / Confidence / Sources Used)
   → Reply + 📚 Web Source cards
```
*Latency target: < 5 s*

### RAG Flow
```
User Query
   → Router → [RAG]
   → Chroma similarity search (cosine, k=3)
   → Format chunks with source + similarity
   → LLM synthesis (Answer / Supporting Excerpts / Sources Used)
   → Reply + 📚 Document Source cards
```
*Latency target: < 3 s*

---

## 🛠️ Technology Stack

| Layer | Choice | Reason |
|---|---|---|
| **Frontend** | Streamlit 1.39 | Fast to ship, native chat components, custom CSS for premium look |
| **Backend / Orchestration** | Python 3.12 | Native ecosystem for all LLM tooling |
| **LLM (Chat)** | Groq · `llama-3.3-70b-versatile` | Best-in-class latency on Llama 3.3 |
| **LLM (Router)** | Groq · `llama-3.1-8b-instant` | Single-token classification, near-zero latency |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (sentence-transformers, local) | Top of MTEB in sub-150 MB class, no API dependency |
| **Vector Database** | ChromaDB (persistent, cosine) | Zero-config, single-file persistence under `vectorstore/` |
| **Search Engine** | DuckDuckGo via `ddgs` | No API key, no rate-limit ceiling for demos |
| **PDF Parser** | `pypdf` | Pure-Python, no system deps |
| **Text Splitter** | `langchain-text-splitters` `RecursiveCharacterTextSplitter` | Reliable, well-tested |
| **Env / Config** | `python-dotenv` | Single `.env` for the only required secret |

---

## 📁 Project Structure

```
project/
├── app.py                       # Streamlit entry point (multi-chat UI)
├── requirements.txt
├── README.md
├── .env.example
├── .streamlit/
│   └── config.toml              # Dark theme
│
├── agents/
│   ├── __init__.py
│   ├── router.py                # LLM query classifier
│   └── orchestrator.py          # (reserved for future LangGraph work)
│
├── tools/
│   ├── __init__.py
│   ├── llm.py                   # Groq adapter + system prompts
│   ├── web_search.py            # Query enhancer + DDG + ranker
│   └── rag.py                   # Retrieval + LLM facade
│
├── rag/
│   ├── __init__.py
│   ├── ingest.py                # PDF→chunks→embeddings→Chroma
│   └── retriever.py             # Top-k similarity search
│
├── utils/
│   ├── __init__.py
│   └── helpers.py               # .env loader
│
├── assets/
│   └── demo_dataset.py          # 3 synthetic enterprise docs
│
├── vectorstore/                 # ChromaDB persistent files
└── data/                        # (optional staging for source PDFs)
```

---

## 🚀 Installation

```bash
# 1. Clone / open the project
cd project

# 2. Use Python 3.12 (3.14 lacks wheels for some deps)
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure secrets
cp .env.example .env
# then edit .env and paste your Groq key
```

---

## 🔑 Environment Variables

`.env`:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Only one secret is required. Get a free key at https://console.groq.com.

---

## ▶️ Running the Application

```bash
source .venv/bin/activate
streamlit run app.py
```

Open <http://localhost:8501>. First RAG query will trigger a one-time download (~133 MB) of the BGE embedding model.

---

## 🎬 Demo Scenarios

| Mode | Try this | What you'll see |
|---|---|---|
| 🧠 General | `What is Artificial Intelligence?` | Direct LLM answer, `User Query → LLM` trace, < 2.5 s. |
| 🌐 Web | `Current NVIDIA stock price` | Query enhanced to `nvidia stock price today NVDA`, 5 ranked source cards, **Confidence** line. |
| 🌐 Web | `Latest AI news` | Synthesised summary citing 5 sources `[1]…[5]`. |
| 📄 RAG | *(after clicking "🚀 Load Demo Dataset")* `What is the leave policy?` | Cited answer from `HR_Policy.pdf` with similarity scores in debug. |
| 📄 RAG | `Explain the onboarding process.` | Cited answer from `Employee_Handbook.pdf`. |
| 🧠 Memory | `Who created Python?` → then `When was it released?` | Second answer uses context from the first turn. |

---

## 📸 Screenshots

| Welcome & hero | Multi-chat sidebar |
|---|---|
| ![Hero](assets/screenshot_hero.png) | ![Chats](assets/screenshot_chats.png) |

| Web Search with Perplexity-style source cards | RAG with retrieval debug |
|---|---|
| ![Web](assets/screenshot_web.png) | ![RAG](assets/screenshot_rag.png) |

---

## 🔭 Future Enhancements

- **LangGraph orchestrator** — replace the linear dispatcher with an explicit graph supporting branching, retries, and multi-step plans.
- **Streaming responses** — token-by-token output in the chat bubble.
- **Hybrid retrieval** — BM25 + dense reranker for noisier corpora.
- **Document parsers** — DOCX, HTML, MD, XLSX in addition to PDF.
- **Persistent multi-user chats** — SQLite-backed history with per-user isolation.
- **Tool use & function calling** — code execution, calculator, calendar.
- **Web sources cache** — TTL-based memoisation to slash repeat-query latency.

---

## 👥 Team Contributions

| Member | Focus |
|---|---|
| *(name)* | Architecture, router, LLM integration |
| *(name)* | RAG pipeline, ChromaDB, embeddings |
| *(name)* | Web search, query enhancement, ranking |
| *(name)* | UI/UX, multi-chat, demo polish |

*Replace with actual team members before submission.*

---

## 📄 License

MIT License — see `LICENSE` file for full text.

---

## 🙏 Acknowledgements

- **Groq** — for the blazing-fast Llama 3 inference API.
- **BAAI** — for the open `bge-small-en-v1.5` embedding model.
- **Chroma** — for a zero-config persistent vector store.
- **DuckDuckGo / `ddgs`** — for a free, no-key web search backend.
- **LangChain** — for the well-tested text splitter and message schema.
- **Streamlit** — for letting us ship an enterprise-looking UI in 3 hours.
