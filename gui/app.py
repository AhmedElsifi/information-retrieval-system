from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when running `streamlit run gui/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ir_system.application_controller import IRSystem
from gui.components.search import render_search_box
from gui.components.results import render_results
from gui.components.statistics import render_statistics


@st.cache_resource(show_spinner="Building index...")
def get_ir_system() -> IRSystem:
    system = IRSystem(Path("dataset"))
    system.initialize()
    return system


def main() -> None:
    st.set_page_config(page_title="Information Retrieval System", layout="wide")
    st.title("Information Retrieval System")

    system = get_ir_system()

    tab_search, tab_stats = st.tabs(["Search", "Statistics"])

    with tab_search:
        query, mode, clicked = render_search_box()

        if clicked and query.strip():
            with st.spinner("Searching..."):
                results = system.search(query, mode if mode != "auto" else "auto")
            st.session_state["results"] = results
            st.session_state["last_query"] = query

        if "results" in st.session_state:
            st.markdown(
                f"**Last query:** `{st.session_state.get('last_query', '')}`"
            )
            render_results(st.session_state["results"])

    with tab_stats:
        render_statistics(system.get_statistics(), system.df_idf_table)


if __name__ == "__main__":
    main()