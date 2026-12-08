
import json
import shutil
import hashlib

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

METADATA_DIR = ROOT_DIR / "data/v2/metadata"

VERIFICATION_FILE = (
    METADATA_DIR / "gutenberg_verification.json"
)

REPORT_FILE = (
    METADATA_DIR / "gutenberg_update_report.json"
)

BACKUP_FILE = (
    METADATA_DIR / "corpus_v2_before_metadata_update.json"
)


TITLE_UPDATES = {
    "herodotus_histories_vol1",
    "herodotus_histories_vol2",
    "sophocles_oedipus_trilogy",
    "aeschylus_oresteia"
}


TRANSLATOR_UPDATES = {
    "xenophon_anabasis"
}


ACCEPTED_DIFFERENCES = {
    "hesiod_homerica_collection": {"author"},
    "apollonius_argonautica": {"author"},
    "marcus_aurelius_meditations": {"author"},
    "plutarch_lives_vol1": {"translator"},
    "plutarch_lives_vol2": {"translator"}
}


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def update_document(book, result):

    if result["status"] == "error":
        raise ValueError(
            f"Verification error: {book['id']}"
        )

    if result["gutenberg_id"] != book["gutenberg_id"]:
        raise ValueError("Gutenberg ID mismatch")

    raw_path = RAW_DIR / book["filename"]

    actual_hash = hashlib.sha256(
        raw_path.read_bytes()
    ).hexdigest()

    if actual_hash != book["raw_sha256"]:
        raise ValueError(
            f"Raw fingerprint mismatch: {book['id']}"
        )

    document_id = book["id"]

    extracted = result["extracted_metadata"]

    comparisons = result["comparisons"]

    for field in ("language", "gutenberg_id"):

        if comparisons[field]["status"] != "match":
            raise ValueError(
                f"Unexpected {field} mismatch: "
                f"{document_id}"
            )

    changes = {}

    unresolved = []

    for field in ("title", "author", "translator"):

        comparison = comparisons[field]

        status = comparison["status"]

        if status == "match":
            continue

        if (
            field == "title"
            and document_id in TITLE_UPDATES
        ) or (
            field == "translator"
            and document_id in TRANSLATOR_UPDATES
        ):

            new_value = extracted.get(field)

            if not new_value:
                raise ValueError(
                    f"Missing replacement: {document_id}"
                )

            if book.get(field) != new_value:

                changes[field] = {
                    "before": book.get(field),
                    "after": new_value
                }

                book[field] = new_value

        elif field in ACCEPTED_DIFFERENCES.get(
            document_id, set()
        ):

            # Preserve canonical metadata.
            continue

        else:

            unresolved.append({
                "field": field,
                "status": status
            })

    book["source_metadata"] = extracted

    book["header_verified"] = not any(
        item["status"] != "missing_both"
        for item in unresolved
    )

    book["metadata_review_status"] = (
        "review_pending"
        if not book["header_verified"]
        else "reviewed_incomplete"
        if unresolved
        else "reviewed_complete"
    )

    book["metadata_verification_method"] = (
        "local_header_and_review"
    )

    book["gutenberg_release_date"] = (
        extracted.get("release_date")
    )

    book["gutenberg_last_updated"] = (
        extracted.get("last_updated")
    )

    # Full provenance and copyright checks
    # are separate verification stages.
    book["verified"] = False
    book["copyright_verified"] = False

    return {
        "id": document_id,
        "changes": changes,
        "header_verified": book["header_verified"],
        "status": book["metadata_review_status"],
        "unresolved_fields": unresolved
    }


def main():

    config = read_json(CONFIG_FILE)

    verification = read_json(VERIFICATION_FILE)

    if (
        config["version"]
        != verification["dataset_version"]
    ):
        raise ValueError("Dataset version mismatch")

    books = [
        book for book in config["books"]
        if book["source"] == "Project Gutenberg"
    ]

    results = {
        result["id"]: result
        for result in verification["results"]
    }

    if len(results) != len(verification["results"]):
        raise ValueError("Duplicate verification IDs")

    if set(results) != {
        book["id"] for book in books
    }:
        raise ValueError("Document coverage mismatch")

    updates = []

    print("=" * 75)
    print("SOPHOS - GUTENBERG METADATA UPDATE")
    print("=" * 75)

    for book in books:

        update = update_document(
            book,
            results[book["id"]]
        )

        updates.append(update)

        print(
            f"{book['id']:<38} "
            f"{update['status']}"
        )

        for field, change in update["changes"].items():

            print(f"  Updated {field}")
            print(f"    Before: {change['before']}")
            print(f"    After:  {change['after']}")

    # Preserve the original registry.
    if not BACKUP_FILE.exists():

        shutil.copy2(
            CONFIG_FILE,
            BACKUP_FILE
        )

    status_counts = Counter(
        update["status"]
        for update in updates
    )

    report = {
        "dataset_version": config["version"],
        "documents_reviewed": len(updates),
        "header_verified": sum(
            update["header_verified"]
            for update in updates
        ),
        "documents_with_field_changes": sum(
            bool(update["changes"])
            for update in updates
        ),
        "status_distribution": dict(status_counts),
        "updates": updates
    }

    write_json(CONFIG_FILE, config)

    write_json(REPORT_FILE, report)

    print("\n" + "=" * 75)
    print("UPDATE SUMMARY")
    print("=" * 75)

    print(
        "Documents reviewed:",
        report["documents_reviewed"]
    )

    print(
        "Header verified:",
        report["header_verified"]
    )

    print(
        "Documents with field changes:",
        report["documents_with_field_changes"]
    )

    print(
        "Reviewed complete:",
        status_counts["reviewed_complete"]
    )

    print(
        "Reviewed incomplete:",
        status_counts["reviewed_incomplete"]
    )

    print(
        "Review pending:",
        status_counts["review_pending"]
    )

    print(f"Report: {REPORT_FILE}")
    print("\nMETADATA UPDATE COMPLETED")


if __name__ == "__main__":
    main()
