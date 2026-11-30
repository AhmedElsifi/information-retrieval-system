from __future__ import annotations

import argparse
from pathlib import Path

from src.ir_system.application_controller import IRSystem
from src.ir_system.indexing.document_loader import natural_doc_id_key


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset"

ASSIGNED_QUERIES = [
    '"patient care"',
    '"medical research"',
    '"patient care" AND "medical research"',
    '"patient care" AND NOT "medical research"',
]

MODE_LABELS = {
    "phrase": "Phrase query",
    "boolean_and": "Boolean AND query",
    "boolean_and_not": "Boolean AND NOT query",
    "free": "Term query",
}


def _build_block(label: str, query_text: str, detail: dict) -> list[str]:
    """Return the printed lines for one query."""
    lines = []
    lines.append(f"{label}: {query_text}")

    if detail.get("warning"):
        lines.append(f"Note: {detail['warning']}")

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
        lines.append(f"Intersection: {', '.join(ids) if ids else '(empty)'}")
        lines.append("")
    elif detail["mode"] == "boolean_and_not":
        ids = detail.get("matched_doc_ids") or []
        lines.append(
            "Result (documents containing the first phrase but not "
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


def _emit(lines: list[str], text: str) -> None:
    """Print a line and remember it for the results file."""
    print(text)
    lines.append(text)


def _run_query(system: IRSystem, query_text: str, lines: list[str]) -> None:
    detail = system.search_detailed(query_text)
    label = MODE_LABELS.get(detail["mode"], "Query")
    block = _build_block(label, query_text, detail)
    for line in block:
        _emit(lines, line)


def _run_interactive(system: IRSystem, lines: list[str]) -> None:
    print("Interactive search. Type a query, or q to quit.")
    print("  Term search : patient monitoring")
    print('  Phrase      : "patient care"')
    print('  AND         : "patient care" AND "medical research"')
    print('  AND NOT     : "patient care" AND NOT "medical research"')
    print("  (AND and AND NOT must be written in capital letters)")

    while True:
        try:
            query_text = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if query_text.lower() in ("q", "quit", "exit"):
            break
        if not query_text:
            continue

        _run_query(system, query_text, lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Information Retrieval system (positional index, TF-IDF, cosine ranking)."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=str(DEFAULT_DATASET),
        help="folder that contains the .txt documents (default: ./dataset)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="folder for the saved tables and results (default: ./output)",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="do not ask for queries after the assigned ones",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_dir = Path(args.dataset).expanduser().resolve()
    is_default = dataset_dir == DEFAULT_DATASET.resolve()

    if args.output:
        output_dir = Path(args.output).expanduser().resolve()
    elif is_default:
        output_dir = PROJECT_ROOT / "output"
    else:
        output_dir = PROJECT_ROOT / f"output_{dataset_dir.name}"

    system = IRSystem(dataset_dir)
    try:
        system.initialize()
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        print(f"Error: {error}")
        return

    try:
        system.export_outputs(output_dir)

        lines: list[str] = []
        stats = system.get_statistics()
        _emit(lines, f"Dataset folder: {dataset_dir}")
        _emit(lines, f"Index built with: {stats['index_engine']}")
        _emit(lines, f"Documents: {stats['num_documents']}")
        _emit(lines, f"Unique terms: {stats['num_terms']}")
        _emit(lines, f"Total tokens: {stats['num_tokens']}")
        _emit(lines, "-" * 70)
        _emit(lines, "")

        # The four assigned queries only make sense for the assigned dataset.
        if is_default:
            for query_text in ASSIGNED_QUERIES:
                _run_query(system, query_text, lines)

        if not args.no_interactive:
            _run_interactive(system, lines)

        results_path = output_dir / "query_results" / "query_results.txt"
        with open(results_path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))
    finally:
        system.shutdown()


if __name__ == "__main__":
    main()