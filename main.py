from __future__ import annotations

from pathlib import Path

from src.ir_system.application_controller import IRSystem
from src.ir_system.indexing.document_loader import natural_doc_id_key


PROJECT_ROOT = Path(__file__).resolve().parent

QUERIES = [
    ('Phrase query',                  '"patient care"'),
    ('Phrase query',                  '"medical research"'),
    ('Boolean AND query',             '"patient care" AND "medical research"'),
    ('Boolean AND NOT query',         '"patient care" AND NOT "medical research"'),
]


def _build_block(label: str, query_text: str, detail: dict) -> list[str]:
    """Return the printed lines for one query."""
    lines = []
    lines.append(f"{label}: {query_text}")

    if detail.get("phrase_details"):
        lines.append(f"  {'Matched document':<18}  {'Starting positions':<20}  {'Phrase token ranges'}")
        for doc_id in sorted(detail["phrase_details"].keys(), key=natural_doc_id_key):
            ranges = detail["phrase_details"][doc_id]
            starts = ", ".join(str(r[0]) for r in ranges)
            span = ", ".join(f"{r[0]}-{r[1]}" for r in ranges)
            lines.append(f"  {doc_id:<18}  {starts:<20}  {span}")
        lines.append("")

    if detail["mode"] == "boolean_and":
        ids = detail.get("matched_doc_ids") or []
        lines.append(f"Expected intersection: {', '.join(ids) if ids else '(empty)'}")
        lines.append("")
    elif detail["mode"] == "boolean_and_not":
        ids = detail.get("matched_doc_ids") or []
        lines.append(
            "Expected result (documents containing the first phrase but not "
            f"the second): {', '.join(ids) if ids else '(empty)'}"
        )
        lines.append("")

    lines.append(f"Query vector length = {detail['query_vector_length']:.6f}")
    lines.append(f"  {'Query term':<12}  {'Weighted TF':>12}  {'Query TF-IDF':>14}  {'Normalized weight':>18}")
    for t in detail["query_terms"]:
        lines.append(
            f"  {t['term']:<12}  {t['weighted_tf']:>12.4f}  "
            f"{t['tfidf']:>14.4f}  {t['normalized_weight']:>18.4f}"
        )
    lines.append("")

    if detail["results"]:
        lines.append(f"  {'Matched document':<18}  {'Similarity':>10}")
        for r in detail["results"]:
            lines.append(f"  {r['doc_id']:<18}  {r['score']:>10.4f}")
        lines.append("")
        lines.append(f"Ranking (highest similarity first): {detail['ranking_string']}")
    else:
        lines.append("No documents were found for this query.")
    lines.append("")
    lines.append("-" * 70)
    lines.append("")
    return lines


def main() -> None:
    system = IRSystem(PROJECT_ROOT / "dataset")
    system.initialize()

    # Save the index and all matrices to the output folder
    system.export_outputs(PROJECT_ROOT / "output")

    lines = []
    stats = system.get_statistics()
    lines.append(f"Documents: {stats['num_documents']}")
    lines.append(f"Unique terms: {stats['num_terms']}")
    lines.append(f"Total tokens: {stats['num_tokens']}")
    lines.append("-" * 70)
    lines.append("")

    for label, query_text in QUERIES:
        detail = system.search_detailed(query_text)
        block = _build_block(label, query_text, detail)
        for line in block:
            lines.append(line)

    text = "\n".join(lines)
    print(text)

    # Save the query results as well
    results_path = PROJECT_ROOT / "output" / "query_results" / "query_results.txt"
    with open(results_path, "w", encoding="utf-8") as file:
        file.write(text)

    system.shutdown()


if __name__ == "__main__":
    main()