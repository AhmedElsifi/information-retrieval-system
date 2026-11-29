from __future__ import annotations

import streamlit as st


ASSIGNED_QUERIES = [
    ("Phrase", '"patient care"'),
    ("Phrase", '"medical research"'),
    ("Boolean AND", '"patient care" AND "medical research"'),
    ("Boolean AND NOT", '"patient care" AND NOT "medical research"'),
]


def render_search_box() -> tuple[str | None, bool]:
    """Return (query_text, submitted). query is None if nothing to run."""
    st.subheader("Assigned queries (from project spec)")

    quick_query: str | None = None
    cols = st.columns(2)
    for i, (label, query_text) in enumerate(ASSIGNED_QUERIES):
        with cols[i % 2]:
            if st.button(
                f"{label}:  {query_text}",
                key=f"quick_query_{i}",
                use_container_width=True,
            ):
                quick_query = query_text

    st.divider()
    st.subheader("Custom query")
    custom_query = st.text_input(
        "Enter a query",
        placeholder='e.g. "patient care"   patient AND medical   patient AND NOT care',
    )
    custom_submitted = st.button("Search", type="primary")

    if quick_query is not None:
        return quick_query, True

    if custom_submitted and custom_query.strip():
        return custom_query.strip(), True

    return None, False