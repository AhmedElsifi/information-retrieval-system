from __future__ import annotations

import re

from ..indexing.document_loader import tokenize_text


def tokenize(text: str) -> list[str]:
    return tokenize_text(text)


def _parse_clause(text: str) -> dict:
    """Parse a clause: either a quoted phrase or a bag of words."""
    stripped = text.strip()
    if stripped.startswith('"') and stripped.endswith('"') and len(stripped) >= 2:
        inner = stripped[1:-1].strip()
        return {"terms": tokenize(inner), "is_phrase": True}
    return {"terms": tokenize(stripped), "is_phrase": False}


def _split_and(text: str) -> list[str]:
    """Split a piece of text on AND and drop empty parts."""
    pieces = []
    for piece in re.split(r"\s+AND\s+", text.strip(), flags=re.IGNORECASE):
        if piece.strip():
            pieces.append(piece.strip())
    return pieces


def _parse_boolean_and_not(text: str) -> dict:
    """Parse queries such as:

        A AND NOT B
        A AND B AND NOT C
        A AND NOT B AND NOT C
        A AND NOT B AND C      (C is a positive condition again)
    """
    parts = re.split(r"\s+AND\s+NOT\s+", text.strip(), flags=re.IGNORECASE)
    if len(parts) == 1:
        parts = re.split(r"\s+NOT\s+", text.strip(), flags=re.IGNORECASE)

    if len(parts) == 1:
        return {
            "mode": "boolean_and_not",
            "positive_clauses": [],
            "negative_clauses": [],
            "positive_terms": [],
            "negative_terms": [],
        }

    # Everything before the first "AND NOT" is positive (split on AND).
    positive_texts = _split_and(parts[0])
    negative_texts = []

    # Text after an "AND NOT": the first piece is excluded, and any later
    # piece that follows a plain AND is a positive condition again.
    for part in parts[1:]:
        pieces = _split_and(part)
        if pieces:
            negative_texts.append(pieces[0])
            for extra in pieces[1:]:
                positive_texts.append(extra)

    positive_clauses = []
    for piece in positive_texts:
        positive_clauses.append(_parse_clause(piece))

    negative_clauses = []
    for piece in negative_texts:
        negative_clauses.append(_parse_clause(piece))

    positive_terms = []
    for clause in positive_clauses:
        for term in clause["terms"]:
            positive_terms.append(term)

    negative_terms = []
    for clause in negative_clauses:
        for term in clause["terms"]:
            negative_terms.append(term)

    return {
        "mode": "boolean_and_not",
        "positive_clauses": positive_clauses,
        "negative_clauses": negative_clauses,
        "positive_terms": positive_terms,
        "negative_terms": negative_terms,
    }


def _parse_boolean_and(text: str) -> dict:
    parts = re.split(r"\s+AND\s+", text, flags=re.IGNORECASE)

    clauses = []
    for part in parts:
        if part.strip():
            clauses.append(_parse_clause(part))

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

    mode can be "auto", "free", "phrase", "boolean_and" or "boolean_and_not".
    In "auto" mode the operators AND / AND NOT must be written in capital
    letters, so a normal word such as "and" is still searched as a term.

    Returns:
        - "mode": one of "phrase", "boolean_and", "boolean_and_not", "free"
        - "positive_clauses": list of {"terms": [...], "is_phrase": bool}
        - "negative_clauses": list of {"terms": [...], "is_phrase": bool}
        - Backward-compatible flat fields:
            "terms" (phrase/free/boolean_and)
            "positive_terms" + "negative_terms" (boolean_and_not)
    """
    text = query_text.strip()
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    if mode == "auto":
        if " AND NOT " in text:
            mode = "boolean_and_not"
        elif " AND " in text:
            mode = "boolean_and"
        elif text.startswith('"') and text.endswith('"') and len(text) >= 2:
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