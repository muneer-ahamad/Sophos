
import json

from pathlib import Path
from collections import defaultdict


ROOT_DIR = Path(__file__).resolve().parents[1]

CORPUS_CONFIG = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

REPORT_PATH = (
    ROOT_DIR
    / "data/v2/metadata/raw_corpus_statistics.json"
)


def main():

    corpus = json.loads(
        CORPUS_CONFIG.read_text(encoding="utf-8")
    )

    categories = defaultdict(
        lambda: {
            "documents": 0,
            "bytes": 0,
            "characters": 0,
            "raw_words": 0
        }
    )

    documents = []
    missing = []

    for book in corpus["books"]:

        filepath = RAW_DIR / book["filename"]

        if not filepath.is_file():

            missing.append(book["filename"])

            continue

        data = filepath.read_bytes()

        text = data.decode("utf-8-sig")

        stats = {
            "id": book["id"],
            "title": book["title"],
            "category": book["category"],
            "bytes": len(data),
            "characters": len(text),
            "raw_words": len(text.split())
        }

        documents.append(stats)

        category = categories[book["category"]]

        category["documents"] += 1

        for field in [
            "bytes",
            "characters",
            "raw_words"
        ]:

            category[field] += stats[field]

    total_bytes = sum(
        d["bytes"] for d in documents
    )

    total_characters = sum(
        d["characters"] for d in documents
    )

    total_words = sum(
        d["raw_words"] for d in documents
    )

    registered_filenames = {
        book["filename"]
        for book in corpus["books"]
    }

    unregistered = sorted(
        path.name
        for path in RAW_DIR.glob("*.txt")
        if path.name not in registered_filenames
    )

    print("=" * 75)
    print("SOPHOS - RAW CORPUS V2 STATISTICS")
    print("=" * 75)

    print(f"Dataset version: {corpus['version']}")

    print(
        f"Registered documents: {len(corpus['books'])}"
    )

    print(f"Available documents: {len(documents)}")

    print(f"Missing files: {len(missing)}")

    print(f"Unregistered files: {len(unregistered)}")

    print(f"Total bytes: {total_bytes:,}")

    print(
        f"Total size: {total_bytes / 1024**2:.2f} MiB"
    )

    print(f"Total characters: {total_characters:,}")

    print(f"Total raw words: {total_words:,}")

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 75)

    print(
        f"{'Category':<15}"
        f"{'Documents':>12}"
        f"{'Raw words':>16}"
        f"{'Share':>12}"
    )

    for name, stats in sorted(
        categories.items(),
        key=lambda item: item[1]["raw_words"],
        reverse=True
    ):

        share = (
            stats["raw_words"] / total_words * 100
            if total_words else 0
        )

        print(
            f"{name:<15}"
            f"{stats['documents']:>12}"
            f"{stats['raw_words']:>16,}"
            f"{share:>11.2f}%"
        )

    report = {
        "dataset_version": corpus["version"],
        "registered_documents": len(corpus["books"]),
        "available_documents": len(documents),
        "missing_files": missing,
        "unregistered_files": unregistered,
        "total_bytes": total_bytes,
        "total_characters": total_characters,
        "total_raw_words": total_words,
        "categories": dict(categories),
        "documents": documents
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"\nReport: {REPORT_PATH}")

    if missing or unregistered:

        print("\nWARNING: Corpus inconsistencies detected")

    print("\nANALYSIS COMPLETED")


if __name__ == "__main__":

    main()
