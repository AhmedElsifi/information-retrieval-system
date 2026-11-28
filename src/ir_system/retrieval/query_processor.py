from __future__ import annotations

import re


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in text.lower().split():
        tokens.append(token)
    return tokens


def _parse_boolean_and_not(text: str) -> dict:
    match = re.search(r"\s+AND\s+NOT\s+", text, flags=re.IGNORECASE)
    if match:
        positive_text = text[: match.start()]
        negative_text = text[match.end():]
    else:
        match = re.search(r"\s+NOT\s+", text, flags=re.IGNORECASE)
        if match:
            positive_text = text[: match.start()]
            negative_text = text[match.end():]
        else:
            return {
                "mode": "boolean_and_not",
                "positive_terms": tokenize(text),
                "negative_terms": [],
            }

    positive_terms = []
    for token in tokenize(positive_text):
        if token not in ("and", "not"):
            positive_terms.append(token)

    negative_terms = []
    for token in tokenize(negative_text):
        if token not in ("and", "not"):
            negative_terms.append(token)

    return {
        "mode": "boolean_and_not",
        "positive_terms": positive_terms,
        "negative_terms": negative_terms,
    }


def _parse_boolean_and(text: str) -> dict:
    parts = re.split(r"\s+AND\s+", text, flags=re.IGNORECASE)
    terms = []

    for part in parts:
        for token in tokenize(part):
            if token != "and":
                terms.append(token)

    return {"mode": "boolean_and", "terms": terms}


def _parse_phrase(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2:
        stripped = stripped[1:-1]
    return {"mode": "phrase", "terms": tokenize(stripped)}


def _parse_free(text: str) -> dict:
    return {"mode": "free", "terms": tokenize(text)}


def process_query(query_text: str, mode: str = "auto") -> dict:
    """Parse a user query into a structured form.

    Returns a dict with keys:
        - "mode": one of "phrase", "boolean_and", "boolean_and_not", "free"
        - "terms" (for phrase/boolean_and/free) or
          "positive_terms" + "negative_terms" (for boolean_and_not)
    """
    text = query_text.strip()

    if mode == "auto":
        upper = text.upper()
        if " AND NOT " in upper:
            mode = "boolean_and_not"
        elif " AND " in upper:
            mode = "boolean_and"
        elif text.startswith('"') and text.endswith('"'):
            mode = "phrase"
        else:
            mode = "free"

    if mode == "boolean_and_not":
        return _parse_boolean_and_not(text)
    if mode == "boolean_and":
        return _parse_boolean_and(text)
    if mode == "phrase":
        return _parse_phrase(text)
    return _parse_free(text)