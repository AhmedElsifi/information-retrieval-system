import pytest
import pandas as pd

from src.ir_system.weighting.document_statistics import (
    count_documents,
    calculate_df,
    calculate_idf,
    generate_df_idf_table,
)
from src.ir_system.weighting.tfidf import (
    calculate_tfidf,
    calculate_vector_lengths,
)


def test_calculate_df():
    positional_index = {
        "care": {"d1": [2], "d5": [2, 8]},
        "patient": {"d1": [1], "d2": [1]},
        "medical": {"d5": [5]},
    }
    result = calculate_df(positional_index)
    assert result == {"care": 2, "patient": 2, "medical": 1}


def test_calculate_idf():
    df = {"care": 4, "patient": 10, "medical": 1}
    result = calculate_idf(df, 10)
    assert result["care"] == pytest.approx(0.397940)
    assert result["patient"] == pytest.approx(0.0)
    assert result["medical"] == pytest.approx(1.0)


def test_generate_df_idf_table():
    df = {"care": 4, "patient": 9}
    idf = {"care": 0.397940, "patient": 0.045757}
    result = generate_df_idf_table(df, idf)
    expected = pd.DataFrame(
        {
            "term": ["care", "patient"],
            "df": [4, 9],
            "idf": [0.397940, 0.045757],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


def test_calculate_df_empty():
    assert calculate_df({}) == {}


def test_calculate_idf_empty():
    assert calculate_idf({}, 0) == {}


def test_generate_df_idf_table_empty():
    result = generate_df_idf_table({}, {})
    assert result.empty
    assert list(result.columns) == ["term", "df", "idf"]


def test_count_documents(tmp_path):
    (tmp_path / "d1.txt").write_text("patient care")
    (tmp_path / "d2.txt").write_text("medical treatment")
    (tmp_path / "d3.txt").write_text("")
    (tmp_path / "notes.csv").write_text("test")
    assert count_documents(tmp_path) == 3


def test_count_documents_empty(tmp_path):
    assert count_documents(tmp_path) == 0


def test_calculate_tfidf():
    weighted_tf = pd.DataFrame(
        {"d1": [1.30103, 0], "d2": [1.0, 0.5]},
        index=["care", "patient"],
    )
    idf_table = pd.DataFrame(
        {"term": ["care", "patient"], "df": [2, 1], "idf": [0.397940, 1.0]}
    )
    result = calculate_tfidf(weighted_tf, idf_table)
    assert result.loc["care", "d1"] == pytest.approx(1.30103 * 0.397940)
    assert result.loc["patient", "d2"] == pytest.approx(0.5)


def test_calculate_vector_lengths():
    tfidf_matrix = pd.DataFrame(
        {"d1": [3.0, 4.0], "d2": [0.0, 5.0]},
        index=["care", "patient"],
    )
    result = calculate_vector_lengths(tfidf_matrix)
    assert result["d1"] == pytest.approx(5.0)
    assert result["d2"] == pytest.approx(5.0)