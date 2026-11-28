from __future__ import annotations

from typing import Any


def _build_with_python(records: list[dict[str, Any]]) -> dict[str, dict[str, list[int]]]:
    index: dict[str, dict[str, list[int]]] = {}

    for record in records:
        term = record["term"]
        doc_id = record["doc_id"]
        position = record["position"]

        if term not in index:
            index[term] = {}
        if doc_id not in index[term]:
            index[term][doc_id] = []

        index[term][doc_id].append(position)

    sorted_index: dict[str, dict[str, list[int]]] = {}
    for term in sorted(index.keys()):
        docs = index[term]
        sorted_docs: dict[str, list[int]] = {}
        for doc_id in sorted(docs.keys()):
            positions = docs[doc_id]
            positions.sort()
            sorted_docs[doc_id] = positions
        sorted_index[term] = sorted_docs

    return sorted_index


def _build_with_spark(records: list[dict[str, Any]], spark_context) -> dict[str, dict[str, list[int]]]:
    records_rdd = spark_context.parallelize(records)

    term_doc_positions = records_rdd.map(
        lambda record: (
            (record["term"], record["doc_id"]),
            record["position"],
        )
    )

    grouped_positions = term_doc_positions.groupByKey()
    sorted_positions = grouped_positions.mapValues(lambda positions: sorted(positions))

    collected_data = sorted_positions.collect()

    positional_index: dict[str, dict[str, list[int]]] = {}

    for (term, doc_id), positions in collected_data:
        if term not in positional_index:
            positional_index[term] = {}
        positional_index[term][doc_id] = positions

    sorted_index: dict[str, dict[str, list[int]]] = {}
    for term in sorted(positional_index.keys()):
        docs = positional_index[term]
        sorted_docs: dict[str, list[int]] = {}
        for doc_id in sorted(docs.keys()):
            sorted_docs[doc_id] = docs[doc_id]
        sorted_index[term] = sorted_docs

    return sorted_index


def _try_create_spark_context():
    """Return a working SparkContext, or None if Spark cannot start."""
    try:
        from pyspark import SparkConf, SparkContext

        conf = SparkConf()
        conf.setMaster("local[*]")
        conf.setAppName("InformationRetrieval")
        # The hostname on this machine contains an underscore,
        # which Spark rejects. Forcing localhost avoids the issue.
        conf.set("spark.driver.host", "127.0.0.1")
        conf.set("spark.driver.bindAddress", "127.0.0.1")

        context = SparkContext.getOrCreate(conf)
        context.setLogLevel("ERROR")
        return context
    except Exception:
        return None


def build_positional_index(
    records: list[dict[str, Any]],
    spark_context=None,
) -> dict[str, dict[str, list[int]]]:
    """Build a positional inverted index.

    Uses Spark when available; falls back to pure Python otherwise so the
    system always works, even on Windows machines where Spark cannot start.
    """
    if not records:
        return {}

    # If the caller did not supply a context, try to create one.
    if spark_context is None:
        spark_context = _try_create_spark_context()

    if spark_context is not None:
        try:
            return _build_with_spark(records, spark_context)
        except Exception:
            # Spark started but failed during processing — fall back.
            pass

    return _build_with_python(records)