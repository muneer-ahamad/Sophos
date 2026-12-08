
import sys
import json
import hashlib

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))


from src.data.gutenberg_metadata import (
    extract_gutenberg_metadata,
    compare_field
)


CORPUS_CONFIG = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

REPORT_FILE = (
    ROOT_DIR
    / "data/v2/metadata/gutenberg_verification.json"
)


COMPARISON_FIELDS = [
    "title",
    "author",
    "translator",
    "language"
]


def verify_document(book):

    path = RAW_DIR / book["filename"]

    raw_data = path.read_bytes()

    actual_hash = hashlib.sha256(
        raw_data
    ).hexdigest()

    if actual_hash != book.get("raw_sha256"):

        raise ValueError(
            "Raw fingerprint mismatch"
        )

    text = raw_data.decode("utf-8-sig")

    extracted = extract_gutenberg_metadata(
        text
    )

    comparisons = {}

    for field in COMPARISON_FIELDS:

        registered = book.get(field)

        observed = extracted.get(field)

        # Map the registry language code
        # to the expected Gutenberg label.
        if field == "language":

            if registered == "en":
                registered = "English"

        comparisons[field] = {
            "registered": book.get(field),
            "extracted": observed,
            "status": compare_field(
                registered, observed
            )
        }

    expected_id = book["gutenberg_id"]

    observed_ids = extracted["gutenberg_ids"]

    if not observed_ids:

        id_status = "missing_in_header"

    elif observed_ids == [expected_id]:

        id_status = "match"

    else:

        id_status = "review_required"

    comparisons["gutenberg_id"] = {
        "registered": expected_id,
        "extracted": observed_ids,
        "status": id_status
    }

    needs_review = any(
        result["status"] != "match"
        for result in comparisons.values()
    )

    return {
        "id": book["id"],
        "filename": book["filename"],
        "gutenberg_id": expected_id,
        "raw_hash_verified": True,
        "extracted_metadata": extracted,
        "comparisons": comparisons,
        "status": (
            "review_required"
            if needs_review
            else "header_match"
        )
    }


def main():

    config = json.loads(
        CORPUS_CONFIG.read_text(
            encoding="utf-8"
        )
    )

    books = [
        book for book in config["books"]
        if book.get("source")
        == "Project Gutenberg"
    ]

    results = []

    field_statistics = {
        field: Counter()
        for field in (
            COMPARISON_FIELDS
            + ["gutenberg_id"]
        )
    }

    print("=" * 75)
    print("SOPHOS - GUTENBERG METADATA VERIFICATION")
    print("=" * 75)

    for book in books:

        try:

            result = verify_document(book)

        except (
            ValueError,
            OSError,
            KeyError
        ) as error:

            result = {
                "id": book["id"],
                "status": "error",
                "error": str(error)
            }

        results.append(result)

        print(
            f"\n{book['id']}"
        )

        print(
            f"Status: {result['status']}"
        )

        if result["status"] == "error":

            print(result["error"])

            continue

        for field, comparison in (
            result["comparisons"].items()
        ):

            status = comparison["status"]

            field_statistics[field][status] += 1

            print(
                f"  {field:<18} {status}"
            )

            if status != "match":

                print(
                    "    Registered:",
                    comparison["registered"]
                )

                print(
                    "    Extracted: ",
                    comparison["extracted"]
                )

    status_counts = Counter(
        result["status"]
        for result in results
    )

    report = {
        "dataset_version": config["version"],
        "verification_method": (
            "local_gutenberg_header_comparison"
        ),
        "documents": len(books),
        "status_distribution": dict(
            status_counts
        ),
        "field_statistics": {
            field: dict(counts)
            for field, counts
            in field_statistics.items()
        },
        "results": results
    }

    temporary = REPORT_FILE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(REPORT_FILE)

    print("\n" + "=" * 75)
    print("FIELD VERIFICATION SUMMARY")
    print("=" * 75)

    for field, counts in field_statistics.items():

        print(f"\n{field.upper()}")

        for status, count in counts.items():

            print(
                f"  {status:<25} {count}"
            )

    print("\n" + "=" * 75)
    print("VERIFICATION SUMMARY")
    print("=" * 75)

    print(f"Documents: {len(books)}")

    print(
        "Header matches:",
        status_counts["header_match"]
    )

    print(
        "Require review:",
        status_counts["review_required"]
    )

    print(
        "Errors:",
        status_counts["error"]
    )

    print(f"Report: {REPORT_FILE}")

    if status_counts["error"]:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
