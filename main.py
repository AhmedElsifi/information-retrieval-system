from __future__ import annotations

from pathlib import Path

from src.ir_system.application_controller import IRSystem
from src.ir_system.indexing.document_loader import natural_doc_id_key


QUERIES = [
    ('Phrase query',                  '"patient care"'),
    ('Phrase query',                  '"medical research"'),
    ('Boolean AND query',             '"patient care" AND "medical research"'),
    ('Boolean AND NOT query',         '"patient care" AND NOT "medical research"'),
]


def _print_block(label: str, query_text: str, detail: dict) -> None:
    print(f"{label}: {query_text}")

    if detail.get("phrase_details"):
        print(f"  {'Matched document':<18}  {'Starting positions':<20}  {'Phrase token ranges'}")
        for doc_id in sorted(detail["phrase_details"].keys(), key=natural_doc_id_key):
            ranges = detail["phrase_details"][doc_id]
            starts = ", ".join(str(r[0]) for r in ranges)
            span = ", ".join(f"{r[0]}-{r[1]}" for r in ranges)
            print(f"  {doc_id:<18}  {starts:<20}  {span}")
        print()

    if detail["mode"] == "boolean_and":
        ids = detail.get("matched_doc_ids") or []
        print(f"Expected intersection: {', '.join(ids) if ids else '(empty)'}")
        print()
    elif detail["mode"] == "boolean_and_not":
        ids = detail.get("matched_doc_ids") or []
        print(
            "Expected result (documents containing the first phrase but not "
            f"the second): {', '.join(ids) if ids else '(empty)'}"
        )
        print()

    print(f"Query vector length = {detail['query_vector_length']:.6f}")
    print(f"  {'Query term':<12}  {'Weighted TF':>12}  {'Query TF-IDF':>14}  {'Normalized weight':>18}")
    for t in detail["query_terms"]:
        print(
            f"  {t['term']:<12}  {t['weighted_tf']:>12.4f}  "
            f"{t['tfidf']:>14.4f}  {t['normalized_weight']:>18.4f}"
        )
    print()

    if detail["results"]:
        print(f"  {'Matched document':<18}  {'Similarity':>10}")
        for r in detail["results"]:
            print(f"  {r['doc_id']:<18}  {r['score']:>10.4f}")
        print()
        print(f"Ranking (highest similarity first): {detail['ranking_string']}")
    else:
        print("(no matching documents)")
    print()
    print("-" * 70)
    print()


def main() -> None:
    system = IRSystem(Path("dataset"))
    system.initialize()

    stats = system.get_statistics()
    print(f"Documents: {stats['num_documents']}")
    print(f"Unique terms: {stats['num_terms']}")
    print(f"Total tokens: {stats['num_tokens']}")
    print("-" * 70)
    print()

    for label, query_text in QUERIES:
        detail = system.search_detailed(query_text)
        _print_block(label, query_text, detail)

    system.shutdown()


if __name__ == "__main__":
    main()