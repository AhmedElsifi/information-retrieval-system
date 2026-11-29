from pathlib import Path

import pytest

from src.ir_system.application_controller import IRSystem


@pytest.fixture(scope="module")
def system():
    dataset = Path(__file__).resolve().parent.parent / "dataset"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "src.ir_system.indexing.positional_index._try_create_spark_context",
            lambda: None,
        )
        ir_system = IRSystem(dataset)
        ir_system.initialize()
    return ir_system


def test_statistics(system):
    stats = system.get_statistics()
    assert stats["num_documents"] == 10
    assert stats["num_terms"] == 28
    assert stats["num_tokens"] == 60


def test_phrase_patient_care(system):
    results = system.search("\"patient care\"")
    assert [r["doc_id"] for r in results] == ["d1", "d5", "d6"]
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert results[1]["score"] == pytest.approx(0.5473, abs=1e-4)
    assert results[2]["score"] == pytest.approx(0.2253, abs=1e-4)


def test_phrase_medical_research(system):
    results = system.search("\"medical research\"")
    assert [r["doc_id"] for r in results] == ["d5", "d3", "d8"]
    assert results[0]["score"] == pytest.approx(0.6325, abs=1e-4)
    assert results[1]["score"] == pytest.approx(0.4715, abs=1e-4)
    assert results[2]["score"] == pytest.approx(0.2970, abs=1e-4)


def test_boolean_and(system):
    results = system.search("\"patient care\" AND \"medical research\"")
    assert [r["doc_id"] for r in results] == ["d5"]
    assert results[0]["score"] == pytest.approx(0.8296, abs=1e-4)


def test_boolean_and_not(system):
    results = system.search("\"patient care\" AND NOT \"medical research\"")
    assert [r["doc_id"] for r in results] == ["d1", "d6"]
    assert results[1]["score"] == pytest.approx(0.2253, abs=1e-4)


def test_phrase_details(system):
    detail = system.search_detailed("\"patient care\"")
    assert detail["phrase_details"]["d5"] == [(1, 2), (7, 8)]
    assert detail["query_vector_length"] == pytest.approx(0.400562, abs=1e-6)


def test_word_not_in_dataset_returns_nothing(system):
    # "Ahmed" does not exist in any document: no error, just no results
    assert system.search("Ahmed") == []

    detail = system.search_detailed("Ahmed")
    assert detail["results"] == []
    assert detail["query_terms"] == []
    assert detail["query_vector_length"] == 0.0
    assert detail["ranking_string"] == ""


def test_phrase_not_in_dataset(system):
    detail = system.search_detailed("\"ahmed ali\"")
    assert detail["results"] == []
    assert detail["matched_doc_ids"] == []


def test_boolean_and_with_unknown_word(system):
    detail = system.search_detailed("\"patient care\" AND \"ahmed\"")
    assert detail["results"] == []
    assert detail["matched_doc_ids"] == []


def test_boolean_and_not_with_unknown_word(system):
    results = system.search("\"patient care\" AND NOT \"ahmed\"")
    assert [r["doc_id"] for r in results] == ["d1", "d5", "d6"]


def test_empty_query(system):
    detail = system.search_detailed("")
    assert detail["results"] == []


def test_export_outputs(system, tmp_path):
    system.export_outputs(tmp_path)
    assert (tmp_path / "positional_index" / "positional_index.json").exists()
    assert (tmp_path / "tf_matrix" / "raw_tf.csv").exists()
    assert (tmp_path / "tf_matrix" / "weighted_tf.csv").exists()
    assert (tmp_path / "df_idf" / "df_idf.csv").exists()
    assert (tmp_path / "tfidf_matrix" / "tfidf_matrix.csv").exists()
    assert (tmp_path / "tfidf_matrix" / "vector_lengths.csv").exists()
    assert (tmp_path / "normalized_matrix" / "normalized_matrix.csv").exists()