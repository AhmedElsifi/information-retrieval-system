from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_tfidf(weighted_tf: pd.DataFrame, idf_table: pd.DataFrame) -> pd.DataFrame:
    idf = idf_table.set_index("term")["idf"]
    tfidf_matrix = weighted_tf.mul(idf, axis=0)
    return tfidf_matrix.fillna(0.0)


def calculate_vector_lengths(matrix: pd.DataFrame) -> pd.Series:
    squared = matrix ** 2
    summed = squared.sum(axis=0)
    lengths = np.sqrt(summed)
    return lengths