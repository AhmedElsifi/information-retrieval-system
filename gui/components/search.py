from __future__ import annotations

import streamlit as st


ASSIGNED_QUERIES = [
    ("Phrase", '"patient care"'),
    ("Phrase", '"medical research"'),
    ("Boolean AND", '"patient care" AND "medical research"'),
    ("Boolean AND NOT", '"patient care" AND NOT "medical research"'),
]

# (label shown to the user, mode value used by the system, example, help text)
QUERY_MODES = [
    (
        "Auto-detect",
        "auto",
        '"patient care"   or   patient AND NOT care',
        'The mode is chosen from the text: quotes = phrase, AND / AND NOT '
        '(capital letters) = Boolean, anything else = term search.',
    ),
    (
        "Term search",
        "free",
        "patient monitoring",
        "Documents that contain any of the words, ranked by similarity.",
    ),
    (
        "Phrase search",
        "phrase",
        "patient care",
        "Documents where the words appear next to each other, in this order.",
    ),
    (
        "Boolean AND",
        "boolean_and",
        '"patient care" AND "medical research"',
        "Documents that match both parts (each part can be a word or a phrase).",
    ),
    (
        "Boolean AND NOT",
        "boolean_and_not",
        '"patient care" AND NOT "medical research"',
        "Documents that match the first part but not the second part.",
    ),
]


def mode_label(mode_value: str) -> str:
    for label, value, _example, _help in QUERY_MODES:
        if value == mode_value:
            return label
    return mode_value


def render_search_box(show_assigned: bool = True) -> tuple[str | None, str, bool]:
    """Return (query_text, mode, submitted). query is None if nothing to run."""
    quick_query: str | None = None

    if show_assigned:
        st.subheader("Assigned queries")
        cols = st.columns(2)
        for i, (label, query_text) in enumerate(ASSIGNED_QUERIES):
            with cols[i % 2]:
                if st.button(
                    f"{label}:  {query_text}",
                    key=f"quick_query_{i}",
                    width="stretch",
                ):
                    quick_query = query_text
        st.divider()

    st.subheader("Custom query")

    labels = [item[0] for item in QUERY_MODES]
    chosen_label = st.selectbox("Query mode", labels, index=0)

    chosen = QUERY_MODES[0]
    for item in QUERY_MODES:
        if item[0] == chosen_label:
            chosen = item

    _label, chosen_mode, example, help_text = chosen
    st.caption(help_text)

    with st.form("custom_query_form"):
        custom_query = st.text_input(
            "Enter a query",
            placeholder=f"e.g. {example}",
        )
        custom_submitted = st.form_submit_button("Search", type="primary")

    if quick_query is not None:
        return quick_query, "auto", True

    if custom_submitted and custom_query.strip():
        return custom_query.strip(), chosen_mode, True

    return None, "auto", False