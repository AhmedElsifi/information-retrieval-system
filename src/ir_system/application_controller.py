from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .indexing.document_loader import natural_doc_id_key, process_dataset
from .indexing.positional_index import build_positional_index_with_info
from .weighting.document_statistics import (
    calculate_df,
    calculate_idf,
    count_documents,
    generate_df_idf_table,
)
from .weighting.normalization import normalize_matrix
from .weighting.term_frequency import (
    calculate_raw_tf,
    calculate_weighted_tf,
    get_document_ids,
)
from .weighting.tfidf import calculate_tfidf, calculate_vector_lengths

from .retrieval.query_processor import process_query
from .retrieval.ranking import rank_documents
from .retrieval.similarity import (
    build_query_vector,
    cosine_similarity,
    match_clause,
    phrase_match_details,
)


class IRSystem:
    """End-to-end Information Retrieval system."""

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)

        self.positional_index = None
        self.index_engine = None
        self.document_ids = None
        self.df_idf_table = None
        self.raw_tf = None
        self.weighted_tf = None
        self.tfidf_matrix = None
        self.vector_lengths = None
        self.normalized_matrix = None
        self.spark_context = None

    # ------------------------------------------------------------------ build

    def initialize(self) -> None:
        records = process_dataset(self.dataset_dir)
        if not records:
            raise ValueError("No documents found in dataset")

        index, engine, context = build_positional_index_with_info(
            records, self.spark_context
        )
        self.positional_index = index
        self.index_engine = engine
        self.spark_context = context

        self.document_ids = get_document_ids(self.positional_index, self.dataset_dir)

        total_documents = count_documents(self.dataset_dir)
        df = calculate_df(self.positional_index)
        idf = calculate_idf(df, total_documents)
        self.df_idf_table = generate_df_idf_table(df, idf)

        self.raw_tf = calculate_raw_tf(self.positional_index, self.document_ids)
        self.weighted_tf = calculate_weighted_tf(self.raw_tf)

        self.tfidf_matrix = calculate_tfidf(self.weighted_tf, self.df_idf_table)

        self.vector_lengths = calculate_vector_lengths(self.tfidf_matrix)
        self.normalized_matrix = normalize_matrix(
            self.tfidf_matrix, self.vector_lengths
        )

    # ------------------------------------------------------------------ query

    def get_document_text(self, doc_id: str) -> str:
        path = self.dataset_dir / f"{doc_id}.txt"
        return path.read_text(encoding="utf-8-sig").strip()

    def _positive_terms(self, query: dict) -> list[str]:
        terms: list[str] = []
        for clause in query["positive_clauses"]:
            for term in clause["terms"]:
                terms.append(term)
        return terms

    def _matching_documents(self, query: dict) -> set[str] | None:
        """Documents allowed by the phrase / Boolean filter.

        Returns None for a free-text query (no filter).
        """
        if query["mode"] == "free":
            return None

        matched: set[str] | None = None
        for clause in query["positive_clauses"]:
            clause_docs = match_clause(self.positional_index, clause)
            if matched is None:
                matched = clause_docs
            else:
                matched = matched & clause_docs

        if matched is None:
            matched = set()

        for clause in query["negative_clauses"]:
            matched = matched - match_clause(self.positional_index, clause)

        return matched

    def search(self, query_text: str, mode: str = "auto") -> list[dict]:
        query = process_query(query_text, mode)

        positive_terms = self._positive_terms(query)
        query_vector = build_query_vector(
            positive_terms, self.weighted_tf, self.df_idf_table
        )
        all_scores = cosine_similarity(query_vector, self.normalized_matrix)

        allowed = self._matching_documents(query)

        if allowed is None:
            ranked = rank_documents(all_scores)
        else:
            scores: dict[str, float] = {}
            for doc_id in allowed:
                scores[doc_id] = all_scores.get(doc_id, 0.0)
            ranked = rank_documents(scores, keep_zero_scores=True)

        results = []
        for doc_id, score in ranked:
            results.append(
                {
                    "doc_id": doc_id,
                    "score": float(score),
                    "text": self.get_document_text(doc_id),
                }
            )
        return results

    def search_detailed(self, query_text: str, mode: str = "auto") -> dict:
        """Return every intermediate value that the results page displays."""
        query = process_query(query_text, mode)

        positive_terms = self._positive_terms(query)

        # --- Query vector details (unique terms, first-appearance order)
        term_counts: dict[str, int] = {}
        for term in positive_terms:
            term_counts[term] = term_counts.get(term, 0) + 1

        seen: set[str] = set()
        unique_terms: list[str] = []
        for term in positive_terms:
            if term not in seen:
                seen.add(term)
                unique_terms.append(term)

        vector = build_query_vector(
            positive_terms, self.weighted_tf, self.df_idf_table
        )
        length = float(np.sqrt((vector ** 2).sum()))
        normalized = vector / length if length > 0 else vector

        query_terms: list[dict] = []
        for term in unique_terms:
            # A word that is not in the dataset has no entry in the vector,
            # so it is skipped instead of crashing.
            if term not in vector.index:
                continue

            tf = term_counts[term]
            weighted_tf_val = 1 + np.log10(tf) if tf > 0 else 0.0
            query_terms.append({
                "term": term,
                "weighted_tf": weighted_tf_val,
                "tfidf": float(vector[term]),
                "normalized_weight": float(normalized[term]),
            })

        # --- Mode-specific match info
        phrase_details = None
        if query["mode"] == "phrase":
            clause = query["positive_clauses"][0]
            phrase_details = phrase_match_details(
                self.positional_index, clause["terms"]
            )

        allowed = self._matching_documents(query)
        matched_doc_ids: list[str] | None = None
        if allowed is not None:
            matched_doc_ids = sorted(allowed, key=natural_doc_id_key)

        # --- Hint when the query does not fit the selected mode
        warning = None
        if query["mode"] == "boolean_and_not" and not query["negative_clauses"]:
            warning = (
                'An AND NOT query needs two parts, for example: '
                '"patient care" AND NOT "medical research".'
            )
        elif query["mode"] == "boolean_and" and len(query["positive_clauses"]) < 2:
            warning = (
                'A Boolean AND query needs two parts, for example: '
                '"patient care" AND "medical research".'
            )

        # --- Ranked results
        results = self.search(query_text, mode)
        ranking_string = " > ".join(r["doc_id"] for r in results)

        return {
            "mode": query["mode"],
            "phrase_details": phrase_details,
            "matched_doc_ids": matched_doc_ids,
            "query_vector_length": length,
            "query_terms": query_terms,
            "results": results,
            "ranking_string": ranking_string,
            "warning": warning,
        }

    # ------------------------------------------------------------- statistics

    def get_statistics(self) -> dict:
        total_tokens = 0
        for documents in self.positional_index.values():
            for positions in documents.values():
                total_tokens += len(positions)

        return {
            "num_documents": len(self.document_ids),
            "num_terms": len(self.positional_index),
            "num_tokens": total_tokens,
            "document_ids": list(self.document_ids),
            "index_engine": self.index_engine,
        }

    # ----------------------------------------------------------------- export

    def export_outputs(self, output_dir: Path) -> None:
        """Save the index and every matrix into the output folder."""
        folders = [
            "positional_index",
            "tf_matrix",
            "df_idf",
            "tfidf_matrix",
            "normalized_matrix",
            "query_results",
        ]
        for folder in folders:
            (output_dir / folder).mkdir(parents=True, exist_ok=True)

        index_path = output_dir / "positional_index" / "positional_index.json"
        with open(index_path, "w", encoding="utf-8") as file:
            json.dump(self.positional_index, file, indent=4)

        self.raw_tf.round(4).to_csv(
            output_dir / "tf_matrix" / "raw_tf.csv", index_label="term"
        )
        self.weighted_tf.round(4).to_csv(
            output_dir / "tf_matrix" / "weighted_tf.csv", index_label="term"
        )
        self.df_idf_table.round(4).to_csv(
            output_dir / "df_idf" / "df_idf.csv", index=False
        )
        self.tfidf_matrix.round(4).to_csv(
            output_dir / "tfidf_matrix" / "tfidf_matrix.csv", index_label="term"
        )
        self.vector_lengths.round(4).to_csv(
            output_dir / "tfidf_matrix" / "vector_lengths.csv",
            header=["vector_length"],
            index_label="document",
        )
        self.normalized_matrix.round(4).to_csv(
            output_dir / "normalized_matrix" / "normalized_matrix.csv",
            index_label="term",
        )

    # ------------------------------------------------------------------ tear

    def shutdown(self) -> None:
        if self.spark_context is not None:
            self.spark_context.stop()
            self.spark_context = None