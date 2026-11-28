from __future__ import annotations

from pathlib import Path

from src.ir_system.application_controller import IRSystem


def main() -> None:
    system = IRSystem(Path("dataset"))
    system.initialize()

    stats = system.get_statistics()
    print(f"Documents: {stats['num_documents']}")
    print(f"Unique terms: {stats['num_terms']}")
    print(f"Total tokens: {stats['num_tokens']}")
    print()

    for query, mode in [
        ("patient care", "free"),
        ('"patient care"', "phrase"),
        ("patient AND medical", "boolean_and"),
        ("patient AND NOT care", "boolean_and_not"),
    ]:
        print(f"Query: {query!r}  (mode={mode})")
        for result in system.search(query, mode)[:5]:
            print(f"  {result['doc_id']:>4}  score={result['score']:.4f}")
        print()

    system.shutdown()


if __name__ == "__main__":
    main()