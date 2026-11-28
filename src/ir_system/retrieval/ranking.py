from __future__ import annotations


def rank_documents(scores: dict[str, float]) -> list[tuple[str, float]]:
    """Sort (doc_id, score) pairs descending, keeping only positive scores."""
    filtered = []
    for doc_id, score in scores.items():
        if score > 0:
            filtered.append((doc_id, score))

    filtered.sort(key=lambda pair: pair[1], reverse=True)
    return filtered