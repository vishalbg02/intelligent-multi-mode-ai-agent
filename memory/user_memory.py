"""
User memory store.

Lives entirely in `st.session_state.user_memory` for the session. Two surfaces:

  • extract_facts(text)        — finds personal facts in a user message
  • detect_memory_question(text) — checks if a user message is asking for a
                                   personal fact (and which key)
  • extract_forget(text)       — checks if the user is asking to forget X
  • store_facts / forget_key / clear_all / get_all — CRUD helpers

The extractor and detector are pure regex — deterministic and free.
"""

from __future__ import annotations

import re
from datetime import datetime

import streamlit as st

MEMORY_STATE_KEY = "user_memory"


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _store() -> dict[str, dict]:
    """Return the (lazy-initialised) memory dict on `st.session_state`."""
    if MEMORY_STATE_KEY not in st.session_state:
        st.session_state[MEMORY_STATE_KEY] = {}
    return st.session_state[MEMORY_STATE_KEY]


def get_all() -> dict[str, dict]:
    """Return a snapshot of every stored fact."""
    return dict(_store())


def get_value(key: str) -> str | None:
    item = _store().get(key)
    return item["value"] if item else None


def store_facts(facts: dict[str, str]) -> list[tuple[str, str]]:
    """Merge `facts` into the store. Returns the list of (key, value) pairs
    that were newly added or updated (i.e. value changed)."""
    changed: list[tuple[str, str]] = []
    store = _store()
    now = datetime.now().strftime("%H:%M:%S")
    for key, value in facts.items():
        if not key or not value:
            continue
        existing = store.get(key, {}).get("value")
        if existing == value:
            continue
        store[key] = {"value": value, "added_at": now, "source": "user"}
        changed.append((key, value))
    return changed


def forget_key(key: str) -> bool:
    return _store().pop(key, None) is not None


def clear_all() -> None:
    _store().clear()


# ---------------------------------------------------------------------------
# Extraction — "My X is Y" style statements
# ---------------------------------------------------------------------------

# Each entry: (pattern, key-template). The first capture group is the value;
# any further groups are interpolated into the key template via `$1`, `$2`.
# Patterns are applied to the lowercased text but the value is taken from the
# ORIGINAL (case-preserved) text using the same span — keeps "Vishal" capitalised.

_EXTRACTORS: list[tuple[re.Pattern, str]] = [
    # Name
    (re.compile(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z\s\-']{0,40})\b", re.I), "name"),
    (re.compile(r"\bcall\s+me\s+([A-Za-z][A-Za-z\s\-']{0,40})\b", re.I), "name"),
    (re.compile(r"\bi\s+am\s+called\s+([A-Za-z][A-Za-z\s\-']{0,40})\b", re.I), "name"),

    # Favourites — capture the noun into the key
    (re.compile(r"\bmy\s+favou?rite\s+([a-z]+)\s+is\s+([^.\n,;!?]{1,60})", re.I),
     "favourite_$1"),
    (re.compile(r"\bi\s+love\s+([^.\n,;!?]{1,60})\s+the\s+most\b", re.I),
     "favourite_thing"),

    # Location
    (re.compile(r"\bi\s+live\s+in\s+([A-Za-z][A-Za-z\s\-,]{1,40})", re.I), "city"),
    (re.compile(r"\bmy\s+city\s+is\s+([A-Za-z][A-Za-z\s\-,]{1,40})", re.I), "city"),
    (re.compile(r"\bi(?:'|\s+a)m\s+from\s+([A-Za-z][A-Za-z\s\-,]{1,40})", re.I),
     "hometown"),

    # Identifiers
    (re.compile(r"\bmy\s+room\s+number\s+is\s+([A-Za-z0-9\-]{1,12})", re.I),
     "room_number"),
    (re.compile(r"\bmy\s+roll\s+(?:number|no\.?)\s+is\s+([A-Za-z0-9\-]{1,20})", re.I),
     "roll_number"),
    (re.compile(r"\bmy\s+phone\s+(?:number|no\.?)\s+is\s+([+\d\s\-]{6,20})", re.I),
     "phone"),
    (re.compile(r"\bmy\s+email\s+is\s+(\S+@\S+)", re.I), "email"),
    (re.compile(r"\bmy\s+age\s+is\s+(\d{1,3})", re.I), "age"),

    # Education / role
    (re.compile(r"\bi\s+am\s+a\s+([A-Za-z][A-Za-z\s]{1,40})\s+student\b", re.I),
     "education"),
    (re.compile(r"\bi\s+study\s+([A-Za-z][A-Za-z\s]{1,40})", re.I), "subject"),
    (re.compile(r"\bi\s+work\s+(?:at|for)\s+([A-Za-z][A-Za-z0-9\s&]{1,40})", re.I),
     "employer"),
    (re.compile(r"\bi\s+work\s+as\s+(?:an?\s+)?([A-Za-z][A-Za-z\s]{1,40})", re.I),
     "role"),

    # Preferences
    (re.compile(r"\bi\s+prefer\s+([^.\n,;!?]{1,60})", re.I), "preference"),
    (re.compile(r"\bi\s+like\s+([^.\n,;!?]{1,60})", re.I), "likes"),
    (re.compile(r"\bi\s+(?:dislike|don'?t\s+like|hate)\s+([^.\n,;!?]{1,60})", re.I),
     "dislikes"),
]


def _clean_value(text: str) -> str:
    text = text.strip().rstrip(".,;:!?")
    # Strip leading articles.
    text = re.sub(r"^(a|an|the)\s+", "", text, flags=re.I)
    return text.strip()


def extract_facts(text: str) -> dict[str, str]:
    """Return `{key: value}` for every personal fact found in `text`.

    Multiple patterns can fire on the same input. Last-write-wins for a key.
    """
    if not text or not text.strip():
        return {}
    out: dict[str, str] = {}
    for pattern, key_template in _EXTRACTORS:
        for m in pattern.finditer(text):
            groups = m.groups()
            if not groups:
                continue
            # Value is the LAST group, key may interpolate earlier groups.
            value = _clean_value(groups[-1])
            if not value:
                continue
            key = key_template
            for i, g in enumerate(groups[:-1], start=1):
                key = key.replace(f"${i}", g.lower().strip())
            out[key.lower()] = value
    return out


# ---------------------------------------------------------------------------
# Memory-question detection — "What is my X?"
# ---------------------------------------------------------------------------

# Pattern → key-template OR sentinel.
_QUESTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+name\b", re.I), "name"),
    (re.compile(r"\bdo\s+you\s+(?:know|remember)\s+my\s+name\b", re.I), "name"),
    (re.compile(r"\bwhat(?:'s|\s+is|\s+was)\s+my\s+favou?rite\s+([a-z]+)\b", re.I),
     "favourite_$1"),
    (re.compile(r"\bwhere\s+do\s+i\s+live\b", re.I), "city"),
    (re.compile(r"\bwhich\s+city\s+(?:am\s+i\s+in|do\s+i\s+live)\b", re.I), "city"),
    (re.compile(r"\bwhere\s+(?:am\s+i\s+from|do\s+i\s+come\s+from)\b", re.I),
     "hometown"),
    (re.compile(r"\bwhat(?:'s|\s+is|\s+was)\s+my\s+room\s+(?:number|no\.?)\b", re.I),
     "room_number"),
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+roll\s+(?:number|no\.?)\b", re.I),
     "roll_number"),
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+phone\s+(?:number|no\.?)\b", re.I),
     "phone"),
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+email\b", re.I), "email"),
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+age\b", re.I), "age"),
    (re.compile(r"\bhow\s+old\s+am\s+i\b", re.I), "age"),
    (re.compile(r"\bwhat\s+do\s+i\s+do\s+for\s+(?:work|a\s+living)\b", re.I), "role"),
    (re.compile(r"\bwhat(?:'s|\s+is)\s+my\s+job\b", re.I), "role"),
    (re.compile(r"\bwhere\s+do\s+i\s+work\b", re.I), "employer"),
    (re.compile(r"\bwhat\s+do\s+i\s+study\b", re.I), "subject"),
    (re.compile(r"\bwhat\s+are\s+my\s+preferences?\b", re.I), "preference"),
    (re.compile(r"\bwhat\s+do\s+i\s+like\b", re.I), "likes"),
    (re.compile(r"\bwhat\s+do\s+i\s+(?:dislike|hate|not\s+like)\b", re.I), "dislikes"),
]

# Generic catchalls.
_GENERIC_MEMORY_QUESTION = re.compile(
    r"\b(what\s+(?:did|do)\s+i\s+(?:say|tell|mention|share)|"
    r"what\s+do\s+you\s+(?:know|remember)\s+about\s+me|"
    r"what\s+have\s+i\s+told\s+you|"
    r"recall\s+what\s+i\s+said)\b",
    re.I,
)


def detect_memory_question(text: str) -> dict | None:
    """Return `{kind, key|None}` if `text` is a memory question, else None.

    `kind` is 'specific' (we identified the exact key) or 'general' (the user
    is asking what we remember about them in general).
    """
    if not text or not text.strip():
        return None
    for pattern, key_template in _QUESTION_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        key = key_template
        for i, g in enumerate(m.groups(), start=1):
            key = key.replace(f"${i}", g.lower().strip())
        return {"kind": "specific", "key": key.lower()}
    if _GENERIC_MEMORY_QUESTION.search(text):
        return {"kind": "general", "key": None}
    return None


# ---------------------------------------------------------------------------
# Forget — "Forget my X"
# ---------------------------------------------------------------------------

_FORGET_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bforget\s+(?:my\s+)?name\b", re.I), "name"),
    (re.compile(r"\bforget\s+my\s+favou?rite\s+([a-z]+)\b", re.I), "favourite_$1"),
    (re.compile(r"\bforget\s+where\s+i\s+live\b", re.I), "city"),
    (re.compile(r"\bforget\s+my\s+room\s+(?:number|no\.?)\b", re.I), "room_number"),
    (re.compile(r"\bforget\s+my\s+roll\s+(?:number|no\.?)\b", re.I), "roll_number"),
    (re.compile(r"\bforget\s+my\s+phone\s+(?:number|no\.?)\b", re.I), "phone"),
    (re.compile(r"\bforget\s+my\s+email\b", re.I), "email"),
    (re.compile(r"\bforget\s+my\s+age\b", re.I), "age"),
    (re.compile(r"\bforget\s+my\s+(?:preferences?|likes|dislikes)\b", re.I), "preference"),
]
_FORGET_ALL = re.compile(
    r"\bforget\s+(?:everything|all\s+(?:about\s+me|my\s+(?:facts|memory|info))|"
    r"my\s+memory)\b",
    re.I,
)


def extract_forget(text: str) -> list[str]:
    """Return the list of keys the user is asking us to forget.

    A special token `"__all__"` is returned when the user asks to forget
    everything.
    """
    if not text or not text.strip():
        return []
    if _FORGET_ALL.search(text):
        return ["__all__"]
    keys: list[str] = []
    for pattern, key_template in _FORGET_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        key = key_template
        for i, g in enumerate(m.groups(), start=1):
            key = key.replace(f"${i}", g.lower().strip())
        keys.append(key.lower())
    return keys


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

# Friendly labels for the dashboard / answers.
_LABELS = {
    "name":           "Name",
    "city":           "City",
    "hometown":       "Hometown",
    "room_number":    "Room number",
    "roll_number":    "Roll number",
    "phone":          "Phone",
    "email":          "Email",
    "age":            "Age",
    "education":      "Education",
    "subject":        "Studying",
    "employer":       "Employer",
    "role":           "Role",
    "preference":     "Preferences",
    "likes":          "Likes",
    "dislikes":       "Dislikes",
}


def label_for(key: str) -> str:
    if key in _LABELS:
        return _LABELS[key]
    if key.startswith("favourite_"):
        return "Favourite " + key.split("favourite_", 1)[1]
    return key.replace("_", " ").capitalize()


def format_memory_block() -> str:
    """Render the full memory as a labelled block for LLM context injection."""
    store = _store()
    if not store:
        return ""
    lines = ["KNOWN USER FACTS:"]
    for k, item in store.items():
        lines.append(f"- {label_for(k)}: {item['value']}")
    return "\n".join(lines)
