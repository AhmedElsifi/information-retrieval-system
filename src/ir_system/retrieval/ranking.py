from __future__ import annotations

from ..indexing.document_loader import natural_doc_id_key


def rank_documents(
    scores: dict[str, float],
    keep_zero_scores: bool = False,
) -> list[tuple[str, float]]:
    """Sort (doc_id, score) pairs from the highest to the lowest score.

    Equal scores are ordered by document number (d2 before d10).
    Documents with a score of 0 are dropped unless keep_zero_scores is True
    (used for phrase / Boolean queries, where the match itself is enough).
    """
    ranked = []
    for doc_id, score in scores.items():
        if keep_zero_scores or score > 0:
            ranked.append((doc_id, score))

    ranked.sort(key=lambda pair: (-round(pair[1], 10), natural_doc_id_key(pair[0])))
    return ranked