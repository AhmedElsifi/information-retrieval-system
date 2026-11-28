from __future__ import annotations

from pathlib import Path

from .indexing.document_loader import process_dataset
from .indexing.positional_index import build_positional_index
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
    boolean_and,
    boolean_and_not,
    build_query_vector,
    cosine_similarity,
    phrase_match,
)


class IRSystem:
    """End-to-end Information Retrieval system.

    Usage:
        system = IRSystem(Path("dataset"))
        system.initialize()
        results = system.search("patient care")
        system.shutdown()
    """

    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir

        self.positional_index = None
        self.document_ids = None
        self.df_idf_table = None
        self.raw_tf = None
        self.weighted_tf = None
        self.tfidf_matrix = None
        self.normalized_matrix = None
        self.spark_context = None

    # ------------------------------------------------------------------ build

    def initialize(self) -> None:
        records = process_dataset(self.dataset_dir)
        if not records:
            raise ValueError("No documents found in dataset")

        self.positional_index = build_positional_index(records, self.spark_context)

        self.document_ids = get_document_ids(self.positional_index)

        total_documents = count_documents(self.dataset_dir)
        df = calculate_df(self.positional_index)
        idf = calculate_idf(df, total_documents)
        self.df_idf_table = generate_df_idf_table(df, idf)

        self.raw_tf = calculate_raw_tf(self.positional_index, self.document_ids)
        self.weighted_tf = calculate_weighted_tf(self.raw_tf)

        self.tfidf_matrix = calculate_tfidf(self.weighted_tf, self.df_idf_table)

        vector_lengths = calculate_vector_lengths(self.tfidf_matrix)
        self.normalized_matrix = normalize_matrix(self.tfidf_matrix, vector_lengths)

    # ------------------------------------------------------------------ query

    def get_document_text(self, doc_id: str) -> str:
        path = self.dataset_dir / f"{doc_id}.txt"
        return path.read_text(encoding="utf-8-sig").strip()

    def search(self, query_text: str, mode: str = "auto") -> list[dict]:
        query = process_query(query_text, mode)

        scores: dict[str, float] = {}

        if query["mode"] == "phrase":
            matched_docs = phrase_match(self.positional_index, query["terms"])
            for doc_id in matched_docs:
                scores[doc_id] = 1.0

        elif query["mode"] == "boolean_and":
            matched_docs = boolean_and(self.positional_index, query["terms"])
            for doc_id in matched_docs:
                scores[doc_id] = 1.0

        elif query["mode"] == "boolean_and_not":
            matched_docs = boolean_and_not(
                self.positional_index,
                query["positive_terms"],
                query["negative_terms"],
            )
            for doc_id in matched_docs:
                scores[doc_id] = 1.0

        else:  # free (vector similarity)
            query_vector = build_query_vector(
                query["terms"],
                self.weighted_tf,
                self.df_idf_table,
            )
            scores = cosine_similarity(query_vector, self.normalized_matrix)

        ranked = rank_documents(scores)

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
        }

    # ------------------------------------------------------------------ tear

    def shutdown(self) -> None:
        if self.spark_context is not None:
            self.spark_context.stop()
            self.spark_context = None