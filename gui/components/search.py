from __future__ import annotations

import streamlit as st


def render_search_box() -> tuple[str, str, bool]:
    """Render search input + mode selector + submit button.

    Returns (query, mode, search_clicked).
    """
    st.subheader("Search")

    query = st.text_input(
        "Enter your query",
        placeholder='Examples:  "patient care"   patient AND care   patient AND NOT care',
    )

    mode = st.selectbox(
        "Query mode",
        options=[
            "auto",
            "free",
            "phrase",
            "boolean_and",
            "boolean_and_not",
        ],
        index=0,
        help=(
            "auto: detect from query syntax\n"
            "free: vector space similarity\n"
            "phrase: exact consecutive term match (use quotes or select this mode)\n"
            "boolean_and: all terms must be present\n"
            "boolean_and_not: positive terms minus negative terms"
        ),
    )

    search_clicked = st.button("Search", type="primary")

    return query, mode, search_clicked