from __future__ import annotations

import numpy as np
import pandas as pd

from ..indexing.document_loader import natural_doc_id_key


def get_document_ids(positional_index: dict) -> list[str]:
    doc_ids = set()

    for documents in positional_index.values():
        for doc_id in documents.keys():
            doc_ids.add(doc_id)

    return sorted(doc_ids, key=natural_doc_id_key)


def calculate_raw_tf(positional_index: dict, document_ids: list[str]) -> pd.DataFrame:
    tf_data = {}

    for term, documents in positional_index.items():
        tf_data[term] = {}
        for doc_id in document_ids:
            positions = documents.get(doc_id, [])
            tf_data[term][doc_id] = len(positions)

    return pd.DataFrame.from_dict(tf_data, orient="index")


def calculate_weighted_tf(tf_matrix: pd.DataFrame) -> pd.DataFrame:
    weighted_tf_matrix = tf_matrix.copy()
    weighted_tf_matrix = weighted_tf_matrix.map(
        lambda tf: 1 + np.log10(tf) if tf > 0 else 0.0
    )
    return weighted_tf_matrix