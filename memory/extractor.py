"""
Structured fact extraction.

The previous extractor applied each regex to the *whole* user message. Patterns
like ``my name is ([A-Za-z\\s...]{0,40})`` greedily ran past the next "and" or
clause boundary, so

    "My name is Jon and I like pizza."

yielded ``name = "Jon and I like pizza"`` and ``likes = "pizza"`` — a single
sentence contaminated two fields.

Fix: split the message into independent clauses first, then apply the
extraction patterns to each clause. A clause holds at most one fact, so greedy
capture can no longer cross fact boundaries. Multiple facts in one sentence
are extracted cleanly.

This keeps the regex-based, deterministic, no-LLM-required design — the bug
was structural (where patterns were applied), not in the patterns themselves.
"""

from __future__ import annotations

import re

# Split on commas, semicolons, and the conjunctions "and" / "but" used to
# join independent clauses. Whitespace on either side is consumed so resulting
# clauses don't carry leading/trailing junk.
_CLAUSE_SPLIT = re.compile(r"\s*(?:,|;|\band\b|\bbut\b)\s*", re.I)


def split_clauses(text: str) -> list[str]:
    """Break a message into per-fact clauses.

    Example:
        "My name is Jon, I live in Bangalore, and I like pizza."
        → ["My name is Jon", "I live in Bangalore", "I like pizza"]
    """
    if not text:
        return []
    parts = _CLAUSE_SPLIT.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def extract_with(
    text: str,
    patterns: list[tuple[re.Pattern, str]],
    clean_value,
) -> dict[str, str]:
    """Run ``patterns`` against each clause in ``text`` and return ``{key: value}``.

    ``patterns`` is the same shape as ``user_memory._EXTRACTORS``:
    a list of ``(compiled_regex, key_template)`` where the last capture group
    is the value and any earlier groups are interpolated into the key template
    via ``$1``, ``$2``, …

    ``clean_value`` is the value normalisation callback (passed in to avoid a
    circular import with ``user_memory``).
    """
    if not text or not text.strip():
        return {}
    out: dict[str, str] = {}
    for clause in split_clauses(text):
        for pattern, key_template in patterns:
            for m in pattern.finditer(clause):
                groups = m.groups()
                if not groups:
                    continue
                value = clean_value(groups[-1])
                if not value:
                    continue
                key = key_template
                for i, g in enumerate(groups[:-1], start=1):
                    key = key.replace(f"${i}", g.lower().strip())
                out[key.lower()] = value
    return out
