from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st


DEFAULT_LABEL = "Default dataset"


def init_dataset_state(default_dir: Path) -> None:
    if "dataset_dir" not in st.session_state:
        st.session_state["dataset_dir"] = str(default_dir)
    if "dataset_label" not in st.session_state:
        st.session_state["dataset_label"] = DEFAULT_LABEL
    if "load_id" not in st.session_state:
        st.session_state["load_id"] = 0


def _activate(path: Path, label: str) -> None:
    """Make a folder the current dataset and clear the old results."""
    st.session_state["dataset_dir"] = str(path)
    st.session_state["dataset_label"] = label
    st.session_state["load_id"] += 1
    st.session_state.pop("detail", None)
    st.session_state.pop("last_query", None)
    st.session_state.pop("last_mode", None)


def render_dataset_import(default_dir: Path) -> None:
    """Sidebar: choose the default dataset, upload .txt files, or give a folder."""
    init_dataset_state(default_dir)

    st.sidebar.header("Dataset")
    source = st.sidebar.radio(
        "Dataset source",
        ["Default dataset", "Upload .txt files", "Folder path"],
    )

    if source == "Default dataset":
        if st.sidebar.button("Use default dataset"):
            _activate(default_dir, DEFAULT_LABEL)

    elif source == "Upload .txt files":
        uploaded_files = st.sidebar.file_uploader(
            "Choose one or more .txt documents",
            type=["txt"],
            accept_multiple_files=True,
        )
        if st.sidebar.button("Build index from uploaded files", disabled=not uploaded_files):
            temp_dir = Path(tempfile.mkdtemp(prefix="ir_dataset_"))
            for uploaded in uploaded_files:
                file_name = Path(uploaded.name).name
                (temp_dir / file_name).write_bytes(uploaded.getbuffer())
            _activate(temp_dir, f"{len(uploaded_files)} uploaded file(s)")

    else:
        folder_text = st.sidebar.text_input("Folder that contains .txt files")
        if st.sidebar.button("Load folder"):
            folder = Path(folder_text.strip().strip('"')).expanduser()
            if not folder.is_dir():
                st.sidebar.error("This folder does not exist.")
            elif not any(folder.glob("*.txt")):
                st.sidebar.error("No .txt files were found in this folder.")
            else:
                _activate(folder, folder.name)

    st.sidebar.caption(f"Current dataset: **{st.session_state['dataset_label']}**")