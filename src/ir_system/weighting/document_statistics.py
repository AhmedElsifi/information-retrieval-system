from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..indexing.document_loader import tokenize_text


# ======================================================================
# ACTIVE VERSION: N counts only documents that contain at least one term.
# To count empty documents as well (they stay in N and get a zero column),
# comment this function out and uncomment the alternative below.
# Also swap get_document_ids in weighting/term_frequency.py.
# ======================================================================
def count_documents(dataset_path: Path) -> int:
    count = 0
    for file in dataset_path.glob("*.txt"):
        if file.is_file():
            text = file.read_text(encoding="utf-8-sig")
            if len(tokenize_text(text)) > 0:
                count += 1
    return count


# ======================================================================
# ALTERNATIVE VERSION (commented out): N counts every .txt file,
# even an empty one.
# ======================================================================
# def count_documents(dataset_path: Path) -> int:
#     count = 0
#     for file in dataset_path.glob("*.txt"):
#         if file.is_file():
#             count += 1
#     return count


def calculate_df(positional_index: dict) -> dict[str, int]:
    df = {}
    for term, documents in positional_index.items():
        df[term] = len(documents)
    return df


def calculate_idf(df: dict[str, int], total_documents: int) -> dict[str, float]:
    idf = {}

    for term, frequency in df.items():
        if frequency > 0 and total_documents > 0:
            idf[term] = float(np.log10(total_documents / frequency))
        else:
            idf[term] = 0.0

    return idf


def generate_df_idf_table(df: dict[str, int], idf: dict[str, float]) -> pd.DataFrame:
    data = []

    for term in df:
        data.append({"term": term, "df": df[term], "idf": idf[term]})

    return pd.DataFrame(data, columns=["term", "df", "idf"])