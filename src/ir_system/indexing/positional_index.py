from __future__ import annotations

import os
import sys
from typing import Any

ENGINE_SPARK = "Apache Spark (PySpark)"
ENGINE_PYTHON = "Plain Python (Spark fallback)"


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


def _spark_required() -> bool:
    """Set the environment variable IR_REQUIRE_SPARK=1 to forbid the fallback."""
    return os.environ.get("IR_REQUIRE_SPARK", "0") == "1"


def _try_create_spark_context():
    """Return a working SparkContext, or None if Spark cannot start."""
    try:
        # Make the Spark workers use the same Python as this program.
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

        from pyspark import SparkConf, SparkContext

        conf = SparkConf()
        conf.setMaster("local[*]")
        conf.setAppName("InformationRetrieval")
        # Forcing localhost avoids hostname problems on some machines
        # (for example host names that contain an underscore).
        conf.set("spark.driver.host", "127.0.0.1")
        conf.set("spark.driver.bindAddress", "127.0.0.1")
        conf.set("spark.ui.enabled", "false")

        context = SparkContext.getOrCreate(conf)
        context.setLogLevel("ERROR")
        return context
    except Exception:
        return None


def build_positional_index_with_info(
    records: list[dict[str, Any]],
    spark_context=None,
):
    """Build a positional inverted index.

    Returns (index, engine_name, spark_context).
    Uses Spark when available; falls back to plain Python otherwise,
    unless IR_REQUIRE_SPARK=1 is set (then an error is raised instead).
    """
    if not records:
        return {}, "none", spark_context

    if spark_context is None:
        spark_context = _try_create_spark_context()

    if spark_context is not None:
        try:
            index = _build_with_spark(records, spark_context)
            return index, ENGINE_SPARK, spark_context
        except Exception:
            if _spark_required():
                raise
    elif _spark_required():
        raise RuntimeError(
            "Apache Spark could not start. Check that Java is installed."
        )

    return _build_with_python(records), ENGINE_PYTHON, spark_context


def build_positional_index(
    records: list[dict[str, Any]],
    spark_context=None,
) -> dict[str, dict[str, list[int]]]:
    """Same as build_positional_index_with_info but returns only the index."""
    index, _engine, _context = build_positional_index_with_info(records, spark_context)
    return index