from __future__ import annotations

import pandas as pd
import streamlit as st


def render_statistics(stats: dict, df_idf_table: pd.DataFrame) -> None:
    st.subheader("System statistics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Documents", stats["num_documents"])
    col2.metric("Unique terms", stats["num_terms"])
    col3.metric("Total tokens", stats["num_tokens"])

    st.markdown("### DF / IDF Table")
    st.dataframe(df_idf_table, use_container_width=True)

    with st.expander("Document list"):
        st.write(stats["document_ids"])