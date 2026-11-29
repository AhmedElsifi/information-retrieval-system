from __future__ import annotations

import numpy as np
import pandas as pd


def boolean_and(positional_index: dict, terms: list[str]) -> set[str]:
    if not terms:
        return set()

    result = None
    for term in terms:
        documents = positional_index.get(term, {})
        docs_set = set(documents.keys())
        if result is None:
            result = docs_set
        else:
            result = result & docs_set
        if not result:
            return set()

    return result if result is not None else set()


def boolean_and_not(
    positional_index: dict,
    positive_terms: list[str],
    negative_terms: list[str],
) -> set[str]:
    positive = boolean_and(positional_index, positive_terms)

    negative: set[str] = set()
    for term in negative_terms:
        documents = positional_index.get(term, {})
        negative = negative | set(documents.keys())

    return positive - negative


def phrase_match_details(
    positional_index: dict,
    terms: list[str],
) -> dict[str, list[tuple[int, int]]]:
    """Return {doc_id: [(start, end), ...]} for consecutive phrase matches."""
    if not terms:
        return {}

    first_docs = positional_index.get(terms[0], {})
    span = len(terms)

    if span == 1:
        return {
            doc_id: [(p, p) for p in positions]
            for doc_id, positions in first_docs.items()
        }

    result: dict[str, list[tuple[int, int]]] = {}
    for doc_id, first_positions in first_docs.items():
        ranges: list[tuple[int, int]] = []
        for start in first_positions:
            ok = True
            for offset in range(1, span):
                term_positions = (
                    positional_index.get(terms[offset], {})
                    .get(doc_id, [])
                )
                if (start + offset) not in term_positions:
                    ok = False
                    break
            if ok:
                ranges.append((start, start + span - 1))
        if ranges:
            result[doc_id] = ranges

    return result


def phrase_match(positional_index: dict, terms: list[str]) -> set[str]:
    return set(phrase_match_details(positional_index, terms).keys())


def match_clause(positional_index: dict, clause: dict) -> set[str]:
    """Match a single parsed clause — phrase or bag-of-words."""
    terms = clause["terms"]
    if not terms:
        return set()

    if clause.get("is_phrase"):
        return phrase_match(positional_index, terms)

    if len(terms) == 1:
        return set(positional_index.get(terms[0], {}).keys())

    return boolean_and(positional_index, terms)


def build_query_vector(
    terms: list[str],
    weighted_tf: pd.DataFrame,
    df_idf_table: pd.DataFrame,
) -> pd.Series:
    term_counts: dict[str, int] = {}
    for term in terms:
        if term in term_counts:
            term_counts[term] += 1
        else:
            term_counts[term] = 1

    idf_lookup: dict[str, float] = {}
    for row in df_idf_table.itertuples(index=False):
        idf_lookup[row.term] = row.idf

    query_values: dict[str, float] = {}
    for term in weighted_tf.index:
        if term in term_counts:
            tf = term_counts[term]
            weighted = 1 + np.log10(tf) if tf > 0 else 0.0
            idf = idf_lookup.get(term, 0.0)
            query_values[term] = weighted * idf
        else:
            query_values[term] = 0.0

    return pd.Series(query_values)


def normalize_vector(vector: pd.Series) -> pd.Series:
    length = np.sqrt((vector ** 2).sum())
    if length > 0:
        return vector / length
    return vector


def cosine_similarity(
    query_vector: pd.Series,
    normalized_matrix: pd.DataFrame,
) -> dict[str, float]:
    query_normalized = normalize_vector(query_vector)

    scores: dict[str, float] = {}
    for doc_id in normalized_matrix.columns:
        score = 0.0
        for term in query_normalized.index:
            score += query_normalized[term] * normalized_matrix.loc[term, doc_id]
        scores[doc_id] = float(score)

    return scores