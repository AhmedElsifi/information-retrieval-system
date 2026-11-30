from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ir_system.indexing.document_loader import natural_doc_id_key


def render_results(detail: dict) -> None:
    """Render every table and line of a query result."""
    if detail is None:
        return

    if detail.get("warning"):
        st.warning(detail["warning"])

    # --- Phrase match details (phrase mode only)
    if detail.get("phrase_details"):
        st.subheader("Phrase match details")
        rows = []
        for doc_id in sorted(detail["phrase_details"].keys(), key=natural_doc_id_key):
            ranges = detail["phrase_details"][doc_id]
            starting_positions = ", ".join(str(r[0]) for r in ranges)
            token_ranges = ", ".join(f"{r[0]}-{r[1]}" for r in ranges)
            rows.append({
                "Matched document": doc_id,
                "Starting positions": starting_positions,
                "Phrase token ranges": token_ranges,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # --- Boolean match summary
    if detail["mode"] == "boolean_and":
        ids = detail.get("matched_doc_ids") or []
        st.info(f"Intersection: {', '.join(ids) if ids else '(empty)'}")
    elif detail["mode"] == "boolean_and_not":
        ids = detail.get("matched_doc_ids") or []
        st.info(
            "Documents containing the first phrase but not the second: "
            f"{', '.join(ids) if ids else '(empty)'}"
        )

    # --- Nothing matched (for example a word that is not in the dataset)
    if not detail["results"]:
        st.warning("No documents were found for this query.")
        return

    # --- Query vector
    st.subheader("Query vector")
    st.markdown(f"**Query vector length = {detail['query_vector_length']:.6f}**")

    if detail["query_terms"]:
        vector_rows = []
        for t in detail["query_terms"]:
            vector_rows.append({
                "Query term": t["term"],
                "Weighted TF": round(t["weighted_tf"], 4),
                "Query TF-IDF": round(t["tfidf"], 4),
                "Normalized query weight": round(t["normalized_weight"], 4),
            })
        st.dataframe(
            pd.DataFrame(vector_rows), width="stretch", hide_index=True
        )
    else:
        st.caption("(no recognised query terms)")

    # --- Similarity table
    st.subheader("Matched documents and similarity")
    sim_rows = []
    for r in detail["results"]:
        sim_rows.append({
            "Matched document": r["doc_id"],
            "Similarity": round(r["score"], 4),
        })
    st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)

    # --- Ranking line
    st.success(f"Ranking (highest similarity first): {detail['ranking_string']}")

    # --- Optional: document contents
    with st.expander("Show document contents"):
        for r in detail["results"]:
            st.markdown(f"**{r['doc_id']}**: `{r['text']}`")