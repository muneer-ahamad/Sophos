
import sys
import json
import time
import hashlib

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.data.validation import validate_corpus


CORPUS_FILE = (
    ROOT_DIR / "data/v2/processed/corpus.jsonl"
)

REPORT_FILE = (
    ROOT_DIR / "data/v2/metadata/quality_report.json"
)

NORMALIZATION_REPORT = (
    ROOT_DIR
    / "data/v2/metadata/normalization_report.json"
)


def load_documents():

    documents = []

    with CORPUS_FILE.open(
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file, start=1
        ):

            if not line.strip():
                continue

            try:

                documents.append(
                    json.loads(line)
                )

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error

    return documents


def main():

    start_time = time.perf_counter()

    documents = load_documents()

    normalization_report = json.loads(
        NORMALIZATION_REPORT.read_text(
            encoding="utf-8"
        )
    )

    corpus_hash = hashlib.sha256(
        CORPUS_FILE.read_bytes()
    ).hexdigest()

    if corpus_hash != normalization_report["output_sha256"]:

        raise ValueError(
            "Corpus fingerprint does not match "
            "the normalization report"
        )

    if not documents:

        raise ValueError("Corpus contains no documents")

    if len(documents) != normalization_report["documents"]:

        raise ValueError(
            "Corpus document count mismatch"
        )

    results = validate_corpus(documents)

    severity_counts = Counter()

    issue_counts = Counter()

    passed = 0

    warning_documents = 0

    failed = 0

    print("=" * 75)
    print("SOPHOS - CORPUS V2 QUALITY VALIDATION")
    print("=" * 75)

    print(f"Documents: {len(documents)}")

    print("Corpus fingerprint: VERIFIED\n")

    for result in results:

        issues = result["issues"]

        errors = [
            issue for issue in issues
            if issue["severity"] == "error"
        ]

        warnings = [
            issue for issue in issues
            if issue["severity"] == "warning"
        ]

        for issue in issues:

            severity_counts[issue["severity"]] += 1

            issue_counts[issue["code"]] += 1

        if errors:

            status = "FAIL"

            failed += 1

        elif warnings:

            status = "WARN"

            warning_documents += 1

        else:

            status = "PASS"

            passed += 1

        print(
            f"[{status}] "
            f"{result['id']:<38} "
            f"Errors: {len(errors):>2} "
            f"Warnings: {len(warnings):>2}"
        )

    elapsed = time.perf_counter() - start_time

    report = {
        "dataset_version": "0.2.0",
        "validation_version": "1.0.0",
        "corpus_sha256": corpus_hash,
        "documents": len(documents),
        "passed_documents": passed,
        "warning_documents": warning_documents,
        "failed_documents": failed,
        "total_errors": severity_counts["error"],
        "total_warnings": severity_counts["warning"],
        "issue_distribution": dict(issue_counts),
        "processing_seconds": elapsed,
        "document_results": results
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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
    print("VALIDATION SUMMARY")
    print("=" * 75)

    print(f"Documents: {len(documents)}")
    print(f"Passed: {passed}")
    print(f"Passed with warnings: {warning_documents}")
    print(f"Failed: {failed}")
    print(f"Total errors: {severity_counts['error']}")
    print(f"Total warnings: {severity_counts['warning']}")

    print("\nISSUE DISTRIBUTION")
    print("-" * 75)

    for code, count in issue_counts.most_common():

        print(f"{code:<40} {count:>6}")

    print(f"\nProcessing time: {elapsed:.2f}s")

    print(f"Report: {REPORT_FILE}")

    if failed:

        print("\nVALIDATION FAILED")

        sys.exit(1)

    elif warning_documents:

        print("\nVALIDATION PASSED WITH WARNINGS")

    else:

        print("\nVALIDATION PASSED")


if __name__ == "__main__":

    main()
