
import re
import json
import hashlib

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

CLEANED_DIR = ROOT_DIR / "data/v2/cleaned"

METADATA_DIR = ROOT_DIR / "data/v2/metadata"

REPORT_FILE = (
    METADATA_DIR / "manual_source_inspection.json"
)

TEXT_REPORT = (
    METADATA_DIR / "manual_source_inspection.txt"
)


EVIDENCE_PATTERNS = {
    "translation_credit": (
        r"translated by|"
        r"translation by|"
        r"translator\s*:"
    ),

    "edition_information": (
        r"\bedition\b|"
        r"\breprinted\b|"
        r"\bpublished by\b"
    ),

    "gutenberg_reference": (
        r"project gutenberg|"
        r"(?:ebook|etext)\s*#\s*\d+"
    ),

    "archive_reference": (
        r"archive\.org|"
        r"internet archive"
    ),

    "copyright_information": (
        r"\bcopyright\b|"
        r"public domain|"
        r"all rights reserved"
    )
}


def extract_evidence(text, limit=5):

    evidence = {}

    lines = text.splitlines()

    for category, pattern in EVIDENCE_PATTERNS.items():

        matches = []

        for index, line in enumerate(lines):

            if not re.search(
                pattern,
                line,
                flags=re.IGNORECASE
            ):
                continue

            start = max(0, index - 2)

            end = min(len(lines), index + 3)

            matches.append({
                "line": index + 1,

                "matched_text": line.strip(),

                "context": "\n".join(
                    lines[start:end]
                )
            })

            if len(matches) >= limit:
                break

        evidence[category] = matches

    return evidence


def inspect_document(book):

    raw_path = RAW_DIR / book["filename"]

    cleaned_path = CLEANED_DIR / book["filename"]

    raw_data = raw_path.read_bytes()

    raw_text = raw_data.decode("utf-8-sig")

    cleaned_text = cleaned_path.read_text(
        encoding="utf-8-sig"
    )

    fingerprint = hashlib.sha256(
        raw_data
    ).hexdigest()

    registered_hash = book.get("raw_sha256")

    if (
        registered_hash
        and registered_hash != fingerprint
    ):
        raise ValueError(
            f"Raw fingerprint mismatch: {book['id']}"
        )

    return {
        "id": book["id"],

        "title": book["title"],

        "author": book["author"],

        "registered_translator": book.get(
            "translator"
        ),

        "registered_source": book.get(
            "source"
        ),

        "registered_source_url": book.get(
            "source_url"
        ),

        "filename": book["filename"],

        "raw_sha256": fingerprint,

        "raw_bytes": len(raw_data),

        "raw_words": len(raw_text.split()),

        "cleaned_words": len(
            cleaned_text.split()
        ),

        "raw_opening": raw_text[:3000],

        "cleaned_opening": cleaned_text[:3000],

        "raw_ending": raw_text[-1500:],

        "bibliographic_evidence": extract_evidence(
            raw_text
        )
    }


def main():

    config = json.loads(
        CONFIG_FILE.read_text(
            encoding="utf-8"
        )
    )

    books = [
        book for book in config["books"]
        if book.get("acquisition_method")
        == "manual"
    ]

    if not books:
        raise ValueError(
            "No manually acquired documents found"
        )

    results = []

    output = []

    print("=" * 75)
    print("SOPHOS - MANUAL SOURCE INSPECTION")
    print("=" * 75)

    for book in books:

        result = inspect_document(book)

        results.append(result)

        evidence_count = sum(
            len(matches)
            for matches in result[
                "bibliographic_evidence"
            ].values()
        )

        print(
            f"{book['id']:<25} "
            f"Evidence matches: {evidence_count}"
        )

        output.extend([
            "=" * 75,

            result["id"],

            f"Title: {result['title']}",

            f"Author: {result['author']}",

            "Registered translator: "
            f"{result['registered_translator']}",

            f"SHA-256: {result['raw_sha256']}",

            f"Raw words: {result['raw_words']:,}",

            f"Cleaned words: "
            f"{result['cleaned_words']:,}",

            "",

            "RAW DOCUMENT OPENING",

            "-" * 75,

            result["raw_opening"],

            "",

            "CLEANED DOCUMENT OPENING",

            "-" * 75,

            result["cleaned_opening"],

            "",

            "RAW DOCUMENT ENDING",

            "-" * 75,

            result["raw_ending"],

            "",

            "BIBLIOGRAPHIC EVIDENCE",

            "-" * 75
        ])

        for category, matches in result[
            "bibliographic_evidence"
        ].items():

            output.append(
                f"\n{category.upper()}"
            )

            if not matches:

                output.append("No matches")

                continue

            for match in matches:

                output.extend([
                    f"Line {match['line']}:",
                    match["context"],
                    ""
                ])

        output.append("")

    report = {
        "dataset_version": config["version"],

        "inspection_method": (
            "local_textual_evidence"
        ),

        "documents_inspected": len(results),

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

    TEXT_REPORT.write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("INSPECTION SUMMARY")
    print("=" * 75)

    print(
        f"Documents inspected: {len(results)}"
    )

    print(
        f"Fingerprints calculated: {len(results)}"
    )

    print(f"JSON report: {REPORT_FILE}")

    print(f"Text report: {TEXT_REPORT}")

    print("\nSOURCE INSPECTION COMPLETED")


if __name__ == "__main__":

    main()
