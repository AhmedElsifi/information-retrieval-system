from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..indexing.document_loader import natural_doc_id_key


# ======================================================================
# ACTIVE VERSION: only documents that appear in the index (non-empty).
# To include empty documents as zero columns, comment this function out
# and uncomment the alternative below.
# Also swap count_documents in weighting/document_statistics.py.
# ======================================================================
def get_document_ids(positional_index: dict, dataset_dir: Path | None = None) -> list[str]:
    doc_ids = set()

    for documents in positional_index.values():
        for doc_id in documents.keys():
            doc_ids.add(doc_id)

    return sorted(doc_ids, key=natural_doc_id_key)


# ======================================================================
# ALTERNATIVE VERSION (commented out): every .txt file is a document,
# even if it is empty (its column is all zeros).
# ======================================================================
# def get_document_ids(positional_index: dict, dataset_dir: Path | None = None) -> list[str]:
#     doc_ids = set()
#
#     for documents in positional_index.values():
#         for doc_id in documents.keys():
#             doc_ids.add(doc_id)
#
#     if dataset_dir is not None:
#         for file in dataset_dir.glob("*.txt"):
#             if file.is_file():
#                 doc_ids.add(file.stem)
#
#     return sorted(doc_ids, key=natural_doc_id_key)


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