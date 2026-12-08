
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict


ROOT_DIR = Path(__file__).resolve().parents[1]

CORPUS_CONFIG = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

PROCESSED_FILE = (
    ROOT_DIR / "data/v2/processed/corpus.jsonl"
)

REPORT_FILE = (
    ROOT_DIR / "data/v2/metadata/metadata_audit.json"
)


AUDIT_FIELDS = [
    "id",
    "work_id",
    "title",
    "author",
    "translator",
    "category",
    "language",
    "filename",
    "source",
    "source_url",
    "publication_year",
    "copyright_status",
    "is_collection",
    "raw_sha256",
    "verified"
]


REQUIRED_FIELDS = [
    "id",
    "work_id",
    "title",
    "author",
    "category",
    "filename",
    "source"
]


def is_missing(value):

    return (
        value is None
        or (
            isinstance(value, str)
            and not value.strip()
        )
    )


def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_processed_documents():

    documents = {}

    with PROCESSED_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            document = json.loads(line)

            document_id = document["id"]

            if document_id in documents:

                raise ValueError(
                    f"Duplicate processed ID: {document_id}"
                )

            documents[document_id] = document

    return documents


def audit_document(book, processed):

    errors = []
    warnings = []
    missing_fields = []

    document_id = book["id"]

    for field in AUDIT_FIELDS:

        if is_missing(book.get(field)):

            missing_fields.append(field)

    for field in REQUIRED_FIELDS:

        if is_missing(book.get(field)):

            errors.append(
                f"Missing required field: {field}"
            )

    # Check raw document integrity.

    raw_path = RAW_DIR / book["filename"]

    actual_hash = None

    hash_status = "unavailable"

    if not raw_path.is_file():

        errors.append("Raw file missing")

    else:

        actual_hash = file_sha256(raw_path)

        registered_hash = book.get("raw_sha256")

        if registered_hash:

            if registered_hash == actual_hash:

                hash_status = "verified"

            else:

                hash_status = "mismatch"

                errors.append(
                    "Raw SHA-256 mismatch"
                )

        else:

            hash_status = "not_registered"

            warnings.append(
                "Raw fingerprint not registered"
            )

    # Check normalized document consistency.

    document = processed.get(document_id)

    if document is None:

        errors.append(
            "Document missing from normalized corpus"
        )

    else:

        for field in [
            "title",
            "author",
            "work_id",
            "category",
            "filename",
            "source"
        ]:

            if book.get(field) != document.get(field):

                errors.append(
                    f"Registry/corpus mismatch: {field}"
                )

        if (
            actual_hash is not None
            and document.get("raw_sha256")
            != actual_hash
        ):

            errors.append(
                "Processed raw fingerprint mismatch"
            )

    # Source-specific metadata checks.

    if book.get("source") == "Project Gutenberg":

        gutenberg_id = book.get("gutenberg_id")

        if (
            type(gutenberg_id) is not int
            or gutenberg_id <= 0
        ):

            errors.append(
                "Invalid Gutenberg identifier"
            )

        else:

            expected_url = (
                "https://www.gutenberg.org/ebooks/"
                f"{gutenberg_id}"
            )

            if book.get("source_url") != expected_url:

                warnings.append(
                    "Unexpected Gutenberg source URL"
                )

    if is_missing(book.get("translator")):

        warnings.append("Translator unknown")

    if is_missing(book.get("publication_year")):

        warnings.append("Publication year unknown")

    if is_missing(book.get("source_url")):

        warnings.append("Source URL missing")

    if book.get("verified") is not True:

        warnings.append(
            "Metadata verification pending"
        )

    if book.get("copyright_status") in (
        None, "", "unverified"
    ):

        warnings.append(
            "Copyright status unverified"
        )

    if type(book.get("is_collection")) is not bool:

        warnings.append(
            "Collection status missing or invalid"
        )

    return {
        "id": document_id,
        "title": book.get("title"),
        "author": book.get("author"),
        "source": book.get("source"),
        "missing_fields": missing_fields,
        "raw_hash_status": hash_status,
        "actual_raw_sha256": actual_hash,
        "errors": errors,
        "warnings": warnings
    }


def main():

    config = json.loads(
        CORPUS_CONFIG.read_text(encoding="utf-8")
    )

    books = config["books"]

    processed = load_processed_documents()

    results = []

    field_missing_counts = Counter()

    source_counts = Counter()

    hash_counts = Counter()

    work_groups = defaultdict(list)

    ids = [book["id"] for book in books]

    if len(ids) != len(set(ids)):

        raise ValueError("Duplicate registry IDs")

    extra_ids = sorted(
        set(processed) - set(ids)
    )

    print("=" * 75)
    print("SOPHOS - CORPUS V2 METADATA AUDIT")
    print("=" * 75)

    for book in books:

        result = audit_document(book, processed)

        results.append(result)

        field_missing_counts.update(
            result["missing_fields"]
        )

        source_counts[book["source"]] += 1

        hash_counts[result["raw_hash_status"]] += 1

        work_groups[book["work_id"]].append(
            book["id"]
        )

        status = (
            "FAIL" if result["errors"]
            else "WARN" if result["warnings"]
            else "PASS"
        )

        print(
            f"[{status}] "
            f"{book['id']:<38}"
            f"Errors: {len(result['errors']):>2} "
            f"Warnings: {len(result['warnings']):>2}"
        )

    completeness = {}

    for field in AUDIT_FIELDS:

        missing = field_missing_counts[field]

        present = len(books) - missing

        completeness[field] = {
            "present": present,
            "missing": missing,
            "completeness_percent": round(
                100 * present / len(books), 2
            )
        }

    related_works = {
        work_id: members
        for work_id, members in work_groups.items()
        if len(members) > 1
    }

    total_errors = sum(
        len(result["errors"])
        for result in results
    ) + len(extra_ids)

    total_warnings = sum(
        len(result["warnings"])
        for result in results
    )

    report = {
        "dataset_version": config["version"],
        "registered_documents": len(books),
        "processed_documents": len(processed),
        "extra_processed_ids": extra_ids,
        "source_distribution": dict(source_counts),
        "field_completeness": completeness,
        "raw_hash_distribution": dict(hash_counts),
        "related_work_groups": related_works,
        "verified_documents": sum(
            book.get("verified") is True
            for book in books
        ),
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "documents": results
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("METADATA COMPLETENESS")
    print("=" * 75)

    for field, stats in completeness.items():

        print(
            f"{field:<25}"
            f"{stats['present']:>2}/{len(books)} "
            f"({stats['completeness_percent']:>6.2f}%)"
        )

    print("\nSOURCE DISTRIBUTION")

    for source, count in source_counts.items():

        print(f"{source:<30} {count}")

    print("\nRAW FINGERPRINT STATUS")

    for status, count in hash_counts.items():

        print(f"{status:<30} {count}")

    print("\nRELATED WORK GROUPS")

    for work_id, members in related_works.items():

        print(f"{work_id}: {', '.join(members)}")

    print("\n" + "=" * 75)
    print("AUDIT SUMMARY")
    print("=" * 75)

    print(f"Registered documents: {len(books)}")
    print(f"Processed documents: {len(processed)}")
    print(f"Verified documents: {report['verified_documents']}")
    print(f"Total errors: {total_errors}")
    print(f"Total warnings: {total_warnings}")
    print(f"Report: {REPORT_FILE}")

    if total_errors:

        print("\nMETADATA AUDIT FAILED")

        raise SystemExit(1)

    print("\nMETADATA AUDIT COMPLETED")


if __name__ == "__main__":

    main()
