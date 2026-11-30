from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def natural_doc_id_key(doc_id: str) -> list:
    """Sort d2 before d10. Works on bare IDs like 'd2' and on filenames."""
    parts = re.split(r"(\d+)", doc_id)
    key = []

    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())

    return key


def natural_sort_key(path: Path) -> list:
    """Sort d2.txt before d10.txt while remaining filename-independent."""
    return natural_doc_id_key(path.name)


def clean_token(token: str) -> str:
    """Lowercase a token and remove punctuation from both ends.

    "Care," -> "care". Returns "" when nothing is left.
    """
    lowered = token.lower()
    return re.sub(r"^\W+|\W+$", "", lowered)


def tokenize_text(text: str) -> list[str]:
    """Split text on whitespace, lowercase it and clean every token."""
    tokens = []

    for raw_token in text.split():
        token = clean_token(raw_token)
        if token:
            tokens.append(token)

    return tokens


def process_document(file_path: Path) -> list[dict[str, Any]]:
    """Return token records for one document, with positions starting at 1."""
    text = file_path.read_text(encoding="utf-8-sig")
    tokens = tokenize_text(text)

    records = []
    position = 1

    for token in tokens:
        record = {
            "doc_id": file_path.stem,
            "term": token,
            "position": position,
        }
        records.append(record)
        position += 1

    return records


def process_dataset(dataset_dir: Path) -> list[dict[str, Any]]:
    """Dynamically process all .txt files directly inside dataset_dir."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder does not exist: {dataset_dir}")

    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a folder: {dataset_dir}")

    document_files = list(dataset_dir.glob("*.txt"))
    document_files.sort(key=natural_sort_key)

    if len(document_files) == 0:
        raise FileNotFoundError(f"No .txt files found in: {dataset_dir}")

    all_records = []

    for file_path in document_files:
        records = process_document(file_path)
        for record in records:
            all_records.append(record)

    return all_records