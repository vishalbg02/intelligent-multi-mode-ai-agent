"""
Web research orchestrator.

Glues the low-level web_search primitives into a real pipeline:
  intent → variations → parallel search → cross-verify → answer.

Two execution modes:
  • `research(query)` — standard pipeline (3–5 variants, ~5–8 final results).
  • Research-mode (auto-detected for DEEP_INVESTIGATION intent) — extended
    pipeline (8+ variants, structured-report system prompt).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from tools.llm import (
    WEB_RESEARCH_SYSTEM_PROMPT,
    WEB_SYSTEM_PROMPT,
    generate_with_context,
)
from tools.web_search import (
    INTENTS,
    detect_intent,
    enhance_query,
    filter_results,
    format_results_for_prompt,
    generate_query_variations,
    reddit_variant,
    score_result,
    score_to_confidence,
    web_search,
    _keywords,
)

RECOMMENDATION_INTENTS = {"PRODUCT", "COMPARISON"}
RESEARCH_INTENTS = {"DEEP_INVESTIGATION"}

DEFAULT_PARALLEL_SEARCHES = 4
RESEARCH_PARALLEL_SEARCHES = 8
MIN_RESULTS_BEFORE_FALLBACK = 3
FALLBACK_MIN_SCORE = 20
DEFAULT_MIN_SCORE = 30


# ---------------------------------------------------------------------------
# Cross-verification (STEP 7)
# ---------------------------------------------------------------------------

def cross_verify(results: list[dict]) -> dict:
    """Tag each result with `verified_by` — count of distinct other domains
    whose snippet shares ≥3 meaningful tokens with it. Returns aggregate
    `agreement_ratio` for the set."""
    if not results:
        return {"agreement_ratio": 0.0, "verified_count": 0}

    per_domain_tokens: dict[str, set[str]] = {}
    for r in results:
        domain = r.get("domain") or ""
        tokens = _keywords(f"{r.get('title','')} {r.get('snippet','')}")
        per_domain_tokens.setdefault(domain, set()).update(tokens)

    verified = 0
    for r in results:
        domain = r.get("domain") or ""
        mine = _keywords(f"{r.get('title','')} {r.get('snippet','')}")
        overlap_domains = 0
        for other_domain, other_tokens in per_domain_tokens.items():
            if other_domain == domain or not other_domain:
                continue
            if len(mine & other_tokens) >= 3:
                overlap_domains += 1
        r["verified_by"] = overlap_domains
        if overlap_domains >= 1:
            verified += 1

    return {
        "agreement_ratio": round(verified / len(results), 2),
        "verified_count": verified,
    }


# ---------------------------------------------------------------------------
# Multi-search (STEP 3)
# ---------------------------------------------------------------------------

def _run_parallel_searches(queries: list[str],
                           freshness_required: bool,
                           min_score: int,
                           max_workers: int) -> list[dict]:
    """Run each query through `web_search` in parallel, merge + dedupe."""
    out: list[dict] = []
    seen: set[str] = set()

    def _go(q: str) -> list[dict]:
        return web_search(q, max_results=8,
                          freshness_required=freshness_required,
                          min_score=min_score)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for batch in ex.map(_go, queries):
            for r in batch:
                key = (r.get("url") or "").strip().rstrip("/")
                if key and key not in seen:
                    seen.add(key)
                    out.append(r)
    return out


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def research(query: str,
             history: list[dict] | None = None,
             *,
             force_research_mode: bool = False,
             progress: Callable[[str], None] | None = None) -> dict:
    """Run the full web-research pipeline and return a result dict:

        {
            "answer":      str,
            "sources":     [scored result dicts, top N],
            "intent":      {intent, freshness, depth},
            "variations":  [query strings actually run],
            "confidence":  {level, reason, count, …},
            "verification":{agreement_ratio, verified_count},
            "research_mode": bool,
            "raw_count":   int,   # total before filtering
        }

    Never raises — surfaces errors inside `answer`.
    """
    progress = progress or (lambda _msg: None)
    history = list(history or [])
    if not history or history[-1].get("role") != "user":
        history.append({"role": "user", "content": query})

    # STEP 1 — intent
    intent = detect_intent(query)
    research_mode = force_research_mode or intent["intent"] in RESEARCH_INTENTS

    # STEP 2 — variations (+ STEP 8 — Reddit boost for recommendation queries)
    max_variants = 8 if research_mode else 5
    variations = generate_query_variations(query, intent, max_variants=max_variants)
    if intent["intent"] in RECOMMENDATION_INTENTS:
        r_var = reddit_variant(query)
        if r_var not in variations:
            variations.append(r_var)
    progress(f"🧭 Intent: {intent['intent']} · {len(variations)} query variant(s)")

    # STEP 11 — freshness
    freshness_required = intent["freshness"] == "fresh"

    # STEP 3 — parallel multi-search
    max_workers = RESEARCH_PARALLEL_SEARCHES if research_mode else DEFAULT_PARALLEL_SEARCHES
    progress(f"🔍 Running {len(variations)} parallel searches...")
    merged = _run_parallel_searches(
        variations,
        freshness_required=freshness_required,
        min_score=DEFAULT_MIN_SCORE,
        max_workers=max_workers,
    )

    # STEP 12 — fallback if quality is poor
    if len(merged) < MIN_RESULTS_BEFORE_FALLBACK:
        progress("♻️ Few results — broadening search with relaxed scoring...")
        broader = generate_query_variations(query, intent, max_variants=8)
        more = _run_parallel_searches(
            broader,
            freshness_required=False,
            min_score=FALLBACK_MIN_SCORE,
            max_workers=max_workers,
        )
        seen = {(r.get("url") or "").rstrip("/") for r in merged}
        for r in more:
            k = (r.get("url") or "").rstrip("/")
            if k and k not in seen:
                merged.append(r)
                seen.add(k)

    raw_count = len(merged)

    # STEP 4 (re-score after merge — scores already attached by web_search,
    #         keep them) + STEP 5 (final cap + dedupe)
    merged.sort(key=lambda r: r["scores"]["final"], reverse=True)
    top_n = 8 if research_mode else 6
    final = filter_results(merged, min_score=DEFAULT_MIN_SCORE)[:top_n]
    if not final:  # still nothing — relax once more
        final = sorted(merged, key=lambda r: r["scores"]["final"],
                       reverse=True)[:top_n]

    # STEP 7 — cross-verification
    verification = cross_verify(final)
    progress(f"📖 {len(final)} sources kept · "
             f"{verification['verified_count']} cross-verified")

    # STEP 13 — confidence
    confidence = score_to_confidence(final)

    if not final:
        return {
            "answer": ("I couldn't find usable web results for that query. "
                       "Try rephrasing, or ask a more specific question."),
            "sources": [],
            "intent": intent,
            "variations": variations,
            "confidence": confidence,
            "verification": verification,
            "research_mode": research_mode,
            "raw_count": raw_count,
        }

    # STEP 9 / 10 — synthesis
    system_prompt = WEB_RESEARCH_SYSTEM_PROMPT if research_mode else WEB_SYSTEM_PROMPT
    confidence_hint = (
        f"\n\nGuidance: {confidence['count']} sources from "
        f"{confidence.get('distinct_domains', '?')} distinct domains, "
        f"average authority {confidence['avg_authority']}/10, "
        f"cross-verification ratio {verification['agreement_ratio']}. "
        f"Your stated confidence should reflect this."
    )
    progress("✨ Generating answer...")
    try:
        answer = generate_with_context(
            history,
            context_block=format_results_for_prompt(final) + confidence_hint,
            context_label="SEARCH RESULTS",
            system_prompt=system_prompt,
        )
    except Exception as e:
        answer = (f"⚠️ Couldn't synthesise an answer right now. "
                  f"*Details:* `{type(e).__name__}: {e}`")

    return {
        "answer": answer,
        "sources": final,
        "intent": intent,
        "variations": variations,
        "confidence": confidence,
        "verification": verification,
        "research_mode": research_mode,
        "raw_count": raw_count,
    }
