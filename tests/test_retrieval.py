import pytest

from src.ir_system.retrieval.query_processor import process_query
from src.ir_system.retrieval.similarity import (
    boolean_and,
    boolean_and_not,
    phrase_match,
)
from src.ir_system.retrieval.ranking import rank_documents


@pytest.fixture
def positional_index():
    return {
        "patient": {"d1": [1], "d2": [1], "d3": [1]},
        "care": {"d1": [2], "d3": [2]},
        "medical": {"d2": [2]},
    }


def test_process_query_auto_boolean_and_not():
    result = process_query("patient AND NOT care")
    assert result["mode"] == "boolean_and_not"
    assert result["positive_terms"] == ["patient"]
    assert result["negative_terms"] == ["care"]


def test_process_query_auto_boolean_and():
    result = process_query("patient AND medical")
    assert result["mode"] == "boolean_and"
    assert result["terms"] == ["patient", "medical"]


def test_process_query_auto_phrase():
    result = process_query('"patient care"')
    assert result["mode"] == "phrase"
    assert result["terms"] == ["patient", "care"]


def test_process_query_auto_free():
    result = process_query("patient care")
    assert result["mode"] == "free"
    assert result["terms"] == ["patient", "care"]


def test_boolean_and(positional_index):
    assert boolean_and(positional_index, ["patient", "care"]) == {"d1", "d3"}
    assert boolean_and(positional_index, ["patient", "medical"]) == {"d2"}
    assert boolean_and(positional_index, ["care", "medical"]) == set()


def test_boolean_and_not(positional_index):
    result = boolean_and_not(positional_index, ["patient"], ["care"])
    assert result == {"d2"}


def test_phrase_match(positional_index):
    assert phrase_match(positional_index, ["patient", "care"]) == {"d1", "d3"}


def test_rank_documents():
    scores = {"d1": 0.0, "d2": 0.5, "d3": 0.9}
    ranked = rank_documents(scores)
    assert ranked == [("d3", 0.9), ("d2", 0.5)]