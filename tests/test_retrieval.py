import pytest

from src.ir_system.retrieval.query_processor import process_query
from src.ir_system.retrieval.similarity import (
    boolean_and,
    boolean_and_not,
    match_clause,
    phrase_match,
)
from src.ir_system.retrieval.ranking import rank_documents


@pytest.fixture
def positional_index():
    return {
        "patient": {"d1": [1], "d2": [1], "d3": [1]},
        "care":    {"d1": [2], "d3": [2]},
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
    assert result["positive_clauses"][0]["is_phrase"] is True


def test_process_query_auto_free():
    result = process_query("patient care")
    assert result["mode"] == "free"
    assert result["terms"] == ["patient", "care"]


def test_process_query_phrase_and_phrase():
    result = process_query('"patient care" AND "medical research"')
    assert result["mode"] == "boolean_and"
    assert len(result["positive_clauses"]) == 2
    assert result["positive_clauses"][0] == {
        "terms": ["patient", "care"], "is_phrase": True
    }
    assert result["positive_clauses"][1] == {
        "terms": ["medical", "research"], "is_phrase": True
    }
    assert result["terms"] == ["patient", "care", "medical", "research"]


def test_process_query_phrase_and_not_phrase():
    result = process_query('"patient care" AND NOT "medical research"')
    assert result["mode"] == "boolean_and_not"
    assert result["positive_clauses"][0] == {
        "terms": ["patient", "care"], "is_phrase": True
    }
    assert result["negative_clauses"][0] == {
        "terms": ["medical", "research"], "is_phrase": True
    }


def test_boolean_and(positional_index):
    assert boolean_and(positional_index, ["patient", "care"]) == {"d1", "d3"}
    assert boolean_and(positional_index, ["patient", "medical"]) == {"d2"}
    assert boolean_and(positional_index, ["care", "medical"]) == set()


def test_boolean_and_not(positional_index):
    result = boolean_and_not(positional_index, ["patient"], ["care"])
    assert result == {"d2"}


def test_phrase_match(positional_index):
    assert phrase_match(positional_index, ["patient", "care"]) == {"d1", "d3"}


def test_match_clause_phrase(positional_index):
    clause = {"terms": ["patient", "care"], "is_phrase": True}
    assert match_clause(positional_index, clause) == {"d1", "d3"}


def test_match_clause_single_term(positional_index):
    clause = {"terms": ["medical"], "is_phrase": False}
    assert match_clause(positional_index, clause) == {"d2"}


def test_rank_documents():
    scores = {"d1": 0.0, "d2": 0.5, "d3": 0.9}
    ranked = rank_documents(scores)
    assert ranked == [("d3", 0.9), ("d2", 0.5)]