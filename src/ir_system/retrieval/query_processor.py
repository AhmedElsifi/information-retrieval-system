from __future__ import annotations

import re


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in text.lower().split():
        tokens.append(token)
    return tokens


def _parse_clause(text: str) -> dict:
    """Parse a clause — either a quoted phrase or a bag of words."""
    stripped = text.strip()
    if stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2:
        inner = stripped[1:-1].strip()
        return {"terms": tokenize(inner), "is_phrase": True}
    return {"terms": tokenize(stripped), "is_phrase": False}


def _parse_boolean_and_not(text: str) -> dict:
    match = re.search(r"\s+AND\s+NOT\s+", text, flags=re.IGNORECASE)
    if not match:
        match = re.search(r"\s+NOT\s+", text, flags=re.IGNORECASE)

    if not match:
        return {
            "mode": "boolean_and_not",
            "positive_clauses": [],
            "negative_clauses": [],
            "positive_terms": [],
            "negative_terms": [],
        }

    positive_text = text[: match.start()].strip()
    negative_text = text[match.end():].strip()

    positive_clause = _parse_clause(positive_text)
    negative_clause = _parse_clause(negative_text)

    return {
        "mode": "boolean_and_not",
        "positive_clauses": [positive_clause],
        "negative_clauses": [negative_clause],
        "positive_terms": positive_clause["terms"],
        "negative_terms": negative_clause["terms"],
    }


def _parse_boolean_and(text: str) -> dict:
    parts = re.split(r"\s+AND\s+", text, flags=re.IGNORECASE)
    clauses = [_parse_clause(p) for p in parts if p.strip()]

    flat_terms = []
    for clause in clauses:
        for term in clause["terms"]:
            flat_terms.append(term)

    return {
        "mode": "boolean_and",
        "positive_clauses": clauses,
        "negative_clauses": [],
        "terms": flat_terms,
    }


def _parse_phrase(text: str) -> dict:
    clause = _parse_clause(text)
    if not clause["is_phrase"]:
        clause = {"terms": tokenize(text), "is_phrase": True}
    return {
        "mode": "phrase",
        "positive_clauses": [clause],
        "negative_clauses": [],
        "terms": clause["terms"],
    }


def _parse_free(text: str) -> dict:
    terms = tokenize(text)
    return {
        "mode": "free",
        "positive_clauses": [{"terms": terms, "is_phrase": False}],
        "negative_clauses": [],
        "terms": terms,
    }


def process_query(query_text: str, mode: str = "auto") -> dict:
    """Parse a user query into a structured form.

    Returns:
        - "mode": one of "phrase", "boolean_and", "boolean_and_not", "free"
        - "positive_clauses": list of {"terms": [...], "is_phrase": bool}
        - "negative_clauses": list of {"terms": [...], "is_phrase": bool}
        - Backward-compatible flat fields:
            "terms" (phrase/free/boolean_and)
            "positive_terms" + "negative_terms" (boolean_and_not)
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