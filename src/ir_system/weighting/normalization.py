from __future__ import annotations

import numpy as np
import pandas as pd

from .tfidf import calculate_vector_lengths


def normalize_matrix(
    tfidf_matrix: pd.DataFrame,
    vector_lengths: pd.Series | None = None,
) -> pd.DataFrame:
    if vector_lengths is None:
        vector_lengths = calculate_vector_lengths(tfidf_matrix)

    normalized_matrix = tfidf_matrix.copy()

    for doc_id in tfidf_matrix.columns:
        length = vector_lengths[doc_id]
        if length > 0:
            normalized_matrix[doc_id] = tfidf_matrix[doc_id] / length
        else:
            normalized_matrix[doc_id] = 0.0

    return normalized_matrix


def verify_normalized_lengths(normalized_matrix: pd.DataFrame) -> pd.Series:
    lengths = calculate_vector_lengths(normalized_matrix)

    for doc_id, length in lengths.items():
        if not (np.isclose(length, 1.0) or np.isclose(length, 0.0)):
            raise ValueError(f"Document {doc_id} has length {length}, expected 1")

    return lengths