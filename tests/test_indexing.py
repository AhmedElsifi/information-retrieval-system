import pytest

from src.ir_system.indexing.document_loader import (
    natural_doc_id_key,
    process_dataset,
    process_document,
)
from src.ir_system.indexing.positional_index import build_positional_index


@pytest.fixture(autouse=True)
def no_spark(monkeypatch):
    """Use the pure Python index builder so the tests stay fast."""
    monkeypatch.setattr(
        "src.ir_system.indexing.positional_index._try_create_spark_context",
        lambda: None,
    )


def test_natural_doc_id_key():
    ids = ["d10", "d2", "d1"]
    assert sorted(ids, key=natural_doc_id_key) == ["d1", "d2", "d10"]


def test_process_document_lowercases_and_counts_from_one(tmp_path):
    file_path = tmp_path / "d1.txt"
    file_path.write_text("Patient Care")
    records = process_document(file_path)
    assert records == [
        {"doc_id": "d1", "term": "patient", "position": 1},
        {"doc_id": "d1", "term": "care", "position": 2},
    ]


def test_process_dataset_reads_every_file(tmp_path):
    (tmp_path / "d1.txt").write_text("patient care")
    (tmp_path / "d2.txt").write_text("medical research")
    (tmp_path / "notes.csv").write_text("ignored")
    records = process_dataset(tmp_path)
    assert len(records) == 4
    assert records[0]["doc_id"] == "d1"
    assert records[2]["doc_id"] == "d2"


def test_process_dataset_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_dataset(tmp_path / "does_not_exist")


def test_process_dataset_no_txt_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_dataset(tmp_path)


def test_build_positional_index():
    records = [
        {"doc_id": "d1", "term": "patient", "position": 1},
        {"doc_id": "d1", "term": "care", "position": 2},
        {"doc_id": "d2", "term": "patient", "position": 1},
        {"doc_id": "d2", "term": "patient", "position": 3},
    ]
    index = build_positional_index(records)
    assert index == {
        "care": {"d1": [2]},
        "patient": {"d1": [1], "d2": [1, 3]},
    }


def test_build_positional_index_empty():
    assert build_positional_index([]) == {}