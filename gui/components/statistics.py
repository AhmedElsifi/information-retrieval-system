from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ir_system.indexing.document_loader import natural_doc_id_key


def render_system_stats(stats: dict) -> None:
    st.subheader("System overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents (N)", stats["num_documents"])
    col2.metric("Unique terms", stats["num_terms"])
    col3.metric("Total tokens", stats["num_tokens"])

    engine = stats.get("index_engine", "")
    if engine.startswith("Apache Spark"):
        st.success(f"Positional index built with: {engine}")
    else:
        st.warning(f"Positional index built with: {engine}")

    with st.expander("Document IDs"):
        st.write(stats["document_ids"])


def render_positional_index(positional_index: dict) -> None:
    st.subheader("Positional Index")
    st.caption(
        "Each term is shown with the documents that contain it and the "
        "1-based positions of every occurrence."
    )

    rows = []
    for term in sorted(positional_index.keys()):
        docs = positional_index[term]
        parts = []
        for doc_id in sorted(docs.keys(), key=natural_doc_id_key):
            positions_str = ", ".join(str(p) for p in docs[doc_id])
            parts.append(f"{doc_id}:[{positions_str}]")
        rows.append({
            "Term": term,
            "DF": len(docs),
            "Occurrences": ", ".join(parts),
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_tf_matrices(raw_tf: pd.DataFrame, weighted_tf: pd.DataFrame) -> None:
    st.subheader("Term Frequency: Raw")
    st.caption("TF(t, d) = number of occurrences of term t in document d.")
    st.dataframe(raw_tf, width="stretch")

    st.subheader("Term Frequency: Weighted")
    st.caption("Weighted TF = 1 + log10(TF) when TF > 0, otherwise 0.")
    st.dataframe(weighted_tf, width="stretch")


def render_df_idf_table(df_idf_table: pd.DataFrame) -> None:
    st.subheader("Document Frequency (DF) and Inverse Document Frequency (IDF)")
    st.caption("IDF(t) = log10(N / DF(t)) where N = number of documents.")
    st.dataframe(df_idf_table, width="stretch", hide_index=True)


def render_tfidf_and_normalization(
    tfidf_matrix: pd.DataFrame,
    vector_lengths: pd.Series,
    normalized_matrix: pd.DataFrame,
) -> None:
    st.subheader("TF-IDF Matrix")
    st.caption("TF-IDF(t, d) = Weighted TF(t, d) × IDF(t).")
    st.dataframe(tfidf_matrix, width="stretch")

    st.subheader("Document Vector Lengths")
    st.caption("Euclidean (L2) length of every TF-IDF document vector.")
    st.dataframe(
        vector_lengths.to_frame("vector_length"),
        width="stretch",
    )

    st.subheader("Normalized TF-IDF Matrix")
    st.caption(
        "Each document vector divided by its length, so every column "
        "has L2 length 1 (or 0 for empty documents)."
    )
    st.dataframe(normalized_matrix, width="stretch")