from __future__ import annotations

import streamlit as st


def render_results(results: list[dict]) -> None:
    st.subheader("Results")

    if not results:
        st.info("No matching documents were found.")
        return

    st.caption(f"Found {len(results)} document(s).")

    for rank, result in enumerate(results, start=1):
        header = f"#{rank} — {result['doc_id']}  (score: {result['score']:.4f})"
        with st.expander(header, expanded=(rank <= 3)):
            st.write(result["text"])