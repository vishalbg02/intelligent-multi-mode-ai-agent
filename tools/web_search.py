"""
Low-level web search primitives.

Responsibilities:
  1. Intent detection (rule-based, zero LLM cost).
  2. Query rewriting → multiple variants.
  3. DuckDuckGo search via `ddgs`.
  4. Per-result scoring (authority / freshness / relevance / depth).
  5. Bad-source filtering + dedupe.
  6. Confidence scoring across a result set.

The high-level orchestration (multi-search, cross-verification, research mode)
lives in `tools/web_research.py`.
"""

from __future__ import annotations

import re
from datetime import datetime
from urllib.parse import urlparse

# `duckduckgo-search` was renamed to `ddgs`; prefer the new package.
try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover
    from duckduckgo_search import DDGS

MAX_RAW_RESULTS = 10
MAX_FINAL_RESULTS = 5
THIS_YEAR = datetime.now().year

FRESHNESS_TRIGGERS = (
    "current", "today", "latest", "now", "recent", "this week",
    "this month", "this year", "live", "breaking", "new", str(THIS_YEAR),
)

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is",
    "are", "what", "who", "when", "where", "how", "why", "tell", "me",
    "about", "give", "show", "please", "current", "today", "latest",
    "now", "recent", "this", "that", "?", "!", ".", ",",
}


# ---------------------------------------------------------------------------
# STEP 1 — Intent detection
# ---------------------------------------------------------------------------

INTENTS = (
    "LATEST_NEWS",
    "CURRENT_EVENTS",
    "RESEARCH",
    "PRODUCT",
    "COMPARISON",
    "FACT_VERIFICATION",
    "GENERAL_INFO",
    "LOCAL",
    "TRENDING",
    "DEEP_INVESTIGATION",
)

_INTENT_PATTERNS = (
    ("DEEP_INVESTIGATION", re.compile(
        r"\b(research|deep dive|comprehensive|in-?depth|detailed analysis|"
        r"full report|state of|investigate|breakdown of)\b", re.I)),
    ("COMPARISON", re.compile(
        r"\b(vs\.?|versus|compared to|comparison|"
        r"difference between|differences between|"
        r"better than|pros and cons)\b", re.I)),
    ("PRODUCT", re.compile(
        r"\b(best|top|recommended|review of|buy|cheapest|"
        r"under \$|under \d+ rs|affordable|worth it)\b", re.I)),
    ("FACT_VERIFICATION", re.compile(
        r"\b(is it true|fact[- ]?check|debunk|verify|true or false|"
        r"hoax|rumou?r|did .* really)\b", re.I)),
    ("LOCAL", re.compile(
        r"\b(near me|nearby|in (mumbai|delhi|bangalore|chennai|kolkata|"
        r"pune|hyderabad|new york|london|san francisco|tokyo|paris))\b", re.I)),
    ("LATEST_NEWS", re.compile(
        r"\b(latest|breaking|today.?s?|this (week|morning))\s+news|"
        r"\bnews\s+(today|now)\b", re.I)),
    ("CURRENT_EVENTS", re.compile(
        r"\b(current|today|now|live|happening)\b.*"
        r"\b(price|stock|score|match|weather|update)\b", re.I)),
    ("TRENDING", re.compile(
        r"\b(trending|viral|hot|popular right now|going viral)\b", re.I)),
)


def detect_intent(query: str) -> dict:
    """Return `{intent, freshness, depth}` for `query`.

    Pure regex — no LLM call. `freshness` is one of `fresh / normal / any`;
    `depth` is `shallow / medium / deep`.
    """
    if not query or not query.strip():
        return {"intent": "GENERAL_INFO", "freshness": "any", "depth": "shallow"}

    intent = "GENERAL_INFO"
    for name, pattern in _INTENT_PATTERNS:
        if pattern.search(query):
            intent = name
            break

    freshness = "any"
    if re.search(r"\b(today|now|latest|current|breaking|live|this (week|month|year)|"
                 + str(THIS_YEAR) + r")\b", query, re.I):
        freshness = "fresh"
    elif intent in ("LATEST_NEWS", "CURRENT_EVENTS", "TRENDING"):
        freshness = "fresh"
    elif intent in ("DEEP_INVESTIGATION", "RESEARCH"):
        freshness = "normal"

    depth = "medium"
    if intent in ("DEEP_INVESTIGATION", "RESEARCH"):
        depth = "deep"
    elif intent in ("CURRENT_EVENTS", "FACT_VERIFICATION"):
        depth = "shallow"

    return {"intent": intent, "freshness": freshness, "depth": depth}


# ---------------------------------------------------------------------------
# Legacy category + ticker helpers (kept for `enhance_query`)
# ---------------------------------------------------------------------------

_EXPANSIONS = {
    r"\bai\b":   "artificial intelligence",
    r"\bml\b":   "machine learning",
    r"\bipl\b":  "indian premier league",
    r"\bnba\b":  "national basketball association",
    r"\bgpu\b":  "gpu",
    r"\bllm\b":  "large language model",
    r"\busa\b":  "united states",
    r"\buk\b":   "united kingdom",
    r"\beu\b":   "european union",
    r"\bev\b":   "electric vehicle",
}

_TICKERS = {
    "nvidia":    "NVDA", "apple":   "AAPL", "google":  "GOOGL",
    "alphabet":  "GOOGL", "microsoft": "MSFT", "amazon": "AMZN",
    "tesla":     "TSLA", "meta":    "META", "facebook": "META",
    "netflix":   "NFLX", "amd":     "AMD",  "intel":    "INTC",
}

_CATEGORIES = (
    ("stock",   re.compile(r"\b(stock|share|shares|nasdaq|nyse|ticker)\b", re.I)),
    ("crypto",  re.compile(r"\b(bitcoin|btc|ethereum|eth|crypto|coin)\b", re.I)),
    ("metal",   re.compile(r"\b(gold|silver|platinum)\b", re.I)),
    ("weather", re.compile(r"\b(weather|temperature|forecast|rain|snow)\b", re.I)),
    ("news",    re.compile(r"\b(news|headlines|update|updates)\b", re.I)),
    ("sport",   re.compile(r"\b(match|score|game|tournament|cup|fixture)\b", re.I)),
)


def detect_category(query: str) -> str | None:
    for label, pattern in _CATEGORIES:
        if pattern.search(query):
            return label
    return None


def _apply_category_boost(text: str, category: str | None) -> str:
    boost_map = {
        "stock":   " price today",
        "crypto":  " price today USD",
        "metal":   " price per ounce today",
        "weather": " today forecast",
        "news":    " today",
        "sport":   " result",
    }
    extra = boost_map.get(category, "") if category else ""
    if extra and extra.strip() not in text:
        return f"{text}{extra}"
    return text


def _append_ticker(text: str) -> str:
    if not re.search(r"\b(stock|share|shares|price|ticker|nasdaq|nyse)\b", text, re.I):
        return text
    lower = text.lower()
    for company, ticker in _TICKERS.items():
        if ticker and re.search(rf"\b{company}\b", lower) and ticker.lower() not in lower:
            return f"{text} {ticker}"
    return text


def enhance_query(query: str) -> str:
    """Deterministic single-variant query rewrite (legacy entry point)."""
    q = (query or "").strip()
    if not q:
        return q
    category = detect_category(q)
    lower = q.lower()
    lower = re.sub(r"^(what\s+is|what\s+are|tell\s+me\s+about|show\s+me|"
                   r"give\s+me|please)\s+", "", lower)
    lower = re.sub(r"\b(please|kindly)\b", "", lower)
    lower = lower.rstrip("?!. ")
    for pattern, replacement in _EXPANSIONS.items():
        lower = re.sub(pattern, replacement, lower)
    lower = re.sub(r"\bcurrent\b", "", lower)
    lower = _apply_category_boost(lower, category)
    lower = _append_ticker(lower)
    implies_fresh = any(t in lower for t in ("latest", "today", "now", "recent"))
    looks_timesensitive = bool(re.search(
        r"\b(price|news|stock|score|match|weather|update|trend)\b", lower))
    if looks_timesensitive and not implies_fresh:
        lower = f"{lower} today"

    seen: set[str] = set()
    out: list[str] = []
    for tok in lower.split():
        norm = tok if tok.isupper() else tok.lower()
        if norm in seen:
            continue
        seen.add(norm)
        out.append(tok)
    return " ".join(out).strip()


# ---------------------------------------------------------------------------
# STEP 2 — Query rewriting → variations
# ---------------------------------------------------------------------------

def generate_query_variations(query: str, intent: dict | None = None,
                              max_variants: int = 5) -> list[str]:
    """Return between 3 and `max_variants` distinct, useful query variations.

    Pure rule-based: acronym expansion, year stamping, intent-specific
    qualifiers (e.g. "best X reddit" for PRODUCT). Always includes the
    canonical `enhance_query` rewrite as variant #1.
    """
    intent = intent or detect_intent(query)
    primary = enhance_query(query)
    variants: list[str] = []
    variants.append(primary)

    base = re.sub(r"^(what\s+is|tell\s+me\s+about|please)\s+", "",
                  query.strip().lower()).rstrip("?!. ")

    year = str(THIS_YEAR)

    if intent["intent"] in ("LATEST_NEWS", "CURRENT_EVENTS", "TRENDING"):
        variants.append(f"{base} {year}")
        variants.append(f"{base} this week news")
    elif intent["intent"] == "PRODUCT":
        variants.append(f"{base} {year} best")
        variants.append(f"{base} reddit recommendations")
        variants.append(f"top rated {base} review")
    elif intent["intent"] == "COMPARISON":
        variants.append(f"{base} pros and cons")
        variants.append(f"{base} differences explained")
    elif intent["intent"] == "FACT_VERIFICATION":
        variants.append(f"{base} fact check")
        variants.append(f"{base} explained snopes")
    elif intent["intent"] in ("DEEP_INVESTIGATION", "RESEARCH"):
        variants.append(f"{base} overview {year}")
        variants.append(f"{base} market size growth")
        variants.append(f"{base} challenges future trends")
        variants.append(f"{base} statistics report")
    elif intent["intent"] == "LOCAL":
        variants.append(f"{base} {year}")
    else:
        variants.append(f"{base} explained")
        if intent["freshness"] == "fresh":
            variants.append(f"{base} {year}")

    # Always include an acronym-expanded version if it differs.
    expanded = base
    for pat, repl in _EXPANSIONS.items():
        expanded = re.sub(pat, repl, expanded)
    if expanded != base and expanded not in variants:
        variants.append(expanded)

    # Dedupe while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for v in variants:
        v = " ".join(v.split()).strip()
        key = v.lower()
        if v and key not in seen:
            seen.add(key)
            out.append(v)
        if len(out) >= max_variants:
            break

    # Always 3+ variants.
    while len(out) < 3 and len(out) < max_variants:
        out.append(f"{base} {year}")
        out = list(dict.fromkeys(out))
    return out


def reddit_variant(query: str) -> str:
    """Return the Reddit-flavoured search query for recommendation lookups."""
    base = re.sub(r"^(what\s+is|tell\s+me\s+about|please)\s+", "",
                  query.strip().lower()).rstrip("?!. ")
    return f"{base} reddit"


# ---------------------------------------------------------------------------
# STEP 4 — Per-result scoring
# ---------------------------------------------------------------------------

# Domain authority: rough hand-tuned table on a 0-10 scale.
_AUTHORITY: list[tuple[re.Pattern, int]] = [
    (re.compile(r"\.gov(\.|$)"), 10),
    (re.compile(r"\.gov\.[a-z]{2,3}$"), 10),
    (re.compile(r"\.edu(\.|$)"), 9),
    (re.compile(r"\.ac\.[a-z]{2,3}$"), 9),
    (re.compile(r"^(en\.)?wikipedia\.org$"), 7),
    (re.compile(r"^(nature|science|sciencedirect|springer|arxiv|ieee|nih|"
                r"who|imf|worldbank|oecd|un|undp|fao|nasa|esa|noaa)\."), 9),
    (re.compile(r"^(reuters|apnews|bbc|nytimes|wsj|ft|economist|"
                r"theguardian|bloomberg|cnbc|cnn|nbcnews|axios|"
                r"npr|aljazeera)\."), 8),
    (re.compile(r"^(techcrunch|theverge|wired|arstechnica|engadget|"
                r"venturebeat|mit|stanford|harvard)\."), 8),
    (re.compile(r"^(yahoo|finance\.yahoo|investing|marketwatch|"
                r"tradingview|coingecko|coinmarketcap|tradingeconomics)\."), 8),
    (re.compile(r"^(github|stackoverflow|huggingface|openai|anthropic|"
                r"groq|google|microsoft|apple|nvidia|aws|amazon|"
                r"meta|x\.com|twitter)\."), 8),
    (re.compile(r"^(indianexpress|hindustantimes|timesofindia|thehindu|"
                r"livemint|moneycontrol|business-standard|economictimes)\."), 7),
    (re.compile(r"^(medium|substack|dev\.to|hashnode)\."), 5),
    (re.compile(r"^(reddit|quora|stackexchange)\."), 4),
    (re.compile(r"^(blogspot|wordpress|wix|squarespace)\."), 3),
]

# Domains we drop outright.
_BLACKLIST = re.compile(
    r"(^|\.)("
    r"answers\.com|answerout|easternherald|sites2000|insightfulpost|"
    r"contentbot|seoquake|prnewswire|globenewswire|"
    r"medianews4u|webhostingtalk"
    r")(\.|$)"
)


def _domain(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
        return host.lstrip("www.")
    except Exception:
        return ""


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t and t not in _STOPWORDS and len(t) > 1}


def _authority_score(domain: str) -> int:
    if not domain:
        return 0
    for pattern, score in _AUTHORITY:
        if pattern.search(domain):
            return score
    return 5  # default for unknown but not-blacklisted domains


def _freshness_score(snippet: str, title: str) -> int:
    """0–10 based on freshness signals in title/snippet."""
    blob = f"{title} {snippet}".lower()
    score = 5
    if str(THIS_YEAR) in blob:
        score = 9
    elif str(THIS_YEAR - 1) in blob:
        score = 6
    if any(w in blob for w in ("today", "hours ago", "this week", "yesterday",
                               "breaking", "live")):
        score = max(score, 9)
    if re.search(r"\b\d+\s+(min|minute|hour|day)s?\s+ago\b", blob):
        score = 10
    if any(w in blob for w in ("last year", "2023", "2022", "2021", "2020")):
        score = min(score, 4)
    return score


def _relevance_score(result: dict, query_keywords: set[str]) -> int:
    """0–10 keyword overlap with title weighted higher."""
    title = (result.get("title") or "").lower()
    snippet = (result.get("snippet") or "").lower()
    if not (title or snippet):
        return 0
    title_hits = sum(1 for k in query_keywords if k in title)
    snippet_hits = sum(1 for k in query_keywords if k in snippet)
    raw = 2 * title_hits + snippet_hits
    return min(10, raw)


def _depth_score(snippet: str) -> int:
    """0–10 proxy for content depth using snippet length."""
    n = len(snippet or "")
    if n < 40:  return 1
    if n < 80:  return 3
    if n < 150: return 5
    if n < 220: return 7
    return 9


def score_result(result: dict, query_keywords: set[str],
                 freshness_required: bool = False) -> dict:
    """Return the scored result with sub-scores and a 0–100 final score."""
    domain = result.get("domain") or _domain(result.get("url", ""))
    authority = _authority_score(domain)
    fresh = _freshness_score(result.get("snippet", ""), result.get("title", ""))
    relevance = _relevance_score(result, query_keywords)
    depth = _depth_score(result.get("snippet", ""))

    # Weight depends on whether freshness was demanded.
    if freshness_required:
        weights = {"auth": 0.20, "fresh": 0.35, "rel": 0.30, "depth": 0.15}
    else:
        weights = {"auth": 0.30, "fresh": 0.15, "rel": 0.35, "depth": 0.20}

    raw = (
        weights["auth"]  * authority +
        weights["fresh"] * fresh +
        weights["rel"]   * relevance +
        weights["depth"] * depth
    )
    final = round(raw * 10)  # 0..100
    return {
        **result,
        "domain": domain,
        "scores": {
            "authority": authority,
            "freshness": fresh,
            "relevance": relevance,
            "depth": depth,
            "final": final,
        },
    }


# ---------------------------------------------------------------------------
# STEP 5 — Filtering & dedupe
# ---------------------------------------------------------------------------

def filter_results(results: list[dict], min_score: int = 30) -> list[dict]:
    """Drop blacklisted domains, near-duplicates, and low-quality hits."""
    out: list[dict] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for r in results:
        url = (r.get("url") or "").strip().rstrip("/")
        if not url or url in seen_urls:
            continue
        domain = r.get("domain") or _domain(url)
        if _BLACKLIST.search(domain):
            continue
        title_key = re.sub(r"\s+", " ", (r.get("title") or "").lower()).strip()
        if title_key and title_key in seen_titles:
            continue
        scores = r.get("scores") or {}
        if scores.get("final", 0) < min_score:
            continue
        seen_urls.add(url)
        if title_key:
            seen_titles.add(title_key)
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def score_to_confidence(results: list[dict]) -> dict:
    """Return `{level, reason, count, avg_authority, avg_score}`."""
    if not results:
        return {"level": "Low", "reason": "no usable results",
                "count": 0, "avg_authority": 0, "avg_score": 0}
    n = len(results)
    avg_authority = sum(r["scores"]["authority"] for r in results) / n
    avg_score = sum(r["scores"]["final"] for r in results) / n
    distinct_domains = len({r["domain"] for r in results if r.get("domain")})

    if n >= 4 and avg_authority >= 7 and distinct_domains >= 3:
        level, reason = "High", f"{n} sources across {distinct_domains} domains, avg authority {avg_authority:.1f}/10"
    elif n >= 2 and avg_authority >= 5 and distinct_domains >= 2:
        level, reason = "Medium", f"{n} sources, avg authority {avg_authority:.1f}/10"
    else:
        level, reason = "Low", f"only {n} usable source(s)"
    return {"level": level, "reason": reason, "count": n,
            "avg_authority": round(avg_authority, 1),
            "avg_score": round(avg_score, 1),
            "distinct_domains": distinct_domains}


# ---------------------------------------------------------------------------
# Public API — single-shot search (used directly + by the orchestrator)
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = MAX_FINAL_RESULTS,
               *, freshness_required: bool = False,
               min_score: int = 30) -> list[dict]:
    """Search → score → filter → top N. Each result includes a `scores` block."""
    if not query or not query.strip():
        return []
    try:
        raw = DDGS().text(query.strip(), max_results=MAX_RAW_RESULTS) or []
    except Exception:
        return []

    cleaned: list[dict] = []
    for r in raw:
        title = (r.get("title") or "").strip()
        url = (r.get("href") or r.get("url") or "").strip()
        snippet = (r.get("body") or r.get("snippet") or "").strip()
        if not (title or snippet):
            continue
        cleaned.append({
            "title": title, "url": url, "snippet": snippet,
            "domain": _domain(url),
        })

    qk = _keywords(query)
    scored = [score_result(r, qk, freshness_required) for r in cleaned]
    scored.sort(key=lambda r: r["scores"]["final"], reverse=True)
    filtered = filter_results(scored, min_score=min_score)
    return filtered[:max_results]


def format_results_for_prompt(results: list[dict]) -> str:
    """Render results as `SOURCE n` blocks for the synthesis LLM."""
    if not results:
        return "(no search results available)"
    blocks = []
    for i, r in enumerate(results, start=1):
        s = r.get("scores", {})
        blocks.append(
            f"SOURCE {i}\n"
            f"Title: {r['title']}\n"
            f"Domain: {r.get('domain', '')}\n"
            f"Authority: {s.get('authority', '?')}/10  "
            f"Freshness: {s.get('freshness', '?')}/10\n"
            f"Summary: {r['snippet']}\n"
            f"URL: {r['url']}"
        )
    return "\n\n".join(blocks)
