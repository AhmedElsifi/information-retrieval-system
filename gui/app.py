from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ir_system.application_controller import IRSystem
from gui.components.dataset_import import render_dataset_import
from gui.components.search import mode_label, render_search_box
from gui.components.results import render_results
from gui.components.statistics import (
    render_df_idf_table,
    render_positional_index,
    render_system_stats,
    render_tf_matrices,
    render_tfidf_and_normalization,
)

DEFAULT_DATASET = PROJECT_ROOT / "dataset"


@st.cache_resource(show_spinner="Building index...")
def get_ir_system(dataset_dir: str, load_id: int) -> IRSystem:
    # load_id changes every time the user loads a dataset, so the index is
    # rebuilt even when the folder path is the same.
    system = IRSystem(Path(dataset_dir))
    system.initialize()
    return system


def main() -> None:
    st.set_page_config(page_title="Information Retrieval System", layout="wide")
    st.title("Information Retrieval System")

    render_dataset_import(DEFAULT_DATASET)
    st.caption(f"Dataset: {st.session_state['dataset_label']}")

    try:
        system = get_ir_system(
            st.session_state["dataset_dir"],
            st.session_state["load_id"],
        )
    except Exception as error:
        st.error(f"Could not build the index: {error}")
        st.stop()

    is_default = (
        Path(st.session_state["dataset_dir"]).resolve() == DEFAULT_DATASET.resolve()
    )

    (
        tab_search,
        tab_index,
        tab_tf,
        tab_dfidf,
        tab_tfidf,
    ) = st.tabs([
        "Search & Results",
        "Positional Index",
        "Term Frequency",
        "DF / IDF",
        "TF-IDF & Normalization",
    ])

    with tab_search:
        # The assigned queries only make sense for the assigned dataset.
        query, mode, submitted = render_search_box(show_assigned=is_default)

        if submitted and query:
            with st.spinner("Searching..."):
                st.session_state["detail"] = system.search_detailed(query, mode)
            st.session_state["last_query"] = query
            st.session_state["last_mode"] = mode

        if "detail" in st.session_state:
            st.markdown(
                f"**Last query:** `{st.session_state['last_query']}`  "
                f"(mode: {mode_label(st.session_state['last_mode'])})"
            )
            render_results(st.session_state["detail"])

    with tab_index:
        render_system_stats(system.get_statistics())
        st.divider()
        render_positional_index(system.positional_index)

    with tab_tf:
        render_tf_matrices(system.raw_tf, system.weighted_tf)

    with tab_dfidf:
        render_df_idf_table(system.df_idf_table)

    with tab_tfidf:
        render_tfidf_and_normalization(
            system.tfidf_matrix,
            system.vector_lengths,
            system.normalized_matrix,
        )


if __name__ == "__main__":
    main()