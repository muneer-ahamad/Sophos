
import json

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

REPORT_FILE = (
    ROOT_DIR / "data/v2/metadata/quality_report.json"
)

OUTPUT_FILE = (
    ROOT_DIR / "data/v2/metadata/warning_review.txt"
)


PRIORITY = {
    "previous_contamination": 0,
    "production_credit": 1,
    "introduction_heading": 2,
    "footnote_marker": 3,
    "suspicious_character": 4
}


def main():

    report = json.loads(
        REPORT_FILE.read_text(encoding="utf-8")
    )

    warnings = []

    for document in report["document_results"]:

        for issue in document["issues"]:

            if issue["severity"] != "warning":
                continue

            warnings.append({
                "document_id": document["id"],
                "title": document["title"],
                **issue
            })

    warnings.sort(
        key=lambda warning: PRIORITY.get(
            warning["code"], 99
        )
    )

    lines = [
        "=" * 75,
        "SOPHOS - CORPUS V2 WARNING REVIEW",
        "=" * 75,
        f"Total warnings: {len(warnings)}",
        ""
    ]

    for index, warning in enumerate(
        warnings, start=1
    ):

        lines.extend([
            "-" * 75,
            f"WARNING {index}/{len(warnings)}",
            f"Document: {warning['document_id']}",
            f"Title: {warning['title']}",
            f"Code: {warning['code']}",
            f"Message: {warning['message']}"
        ])

        if "character" in warning:

            lines.append(
                f"Character: {warning['character']!r}"
            )

        if "count" in warning:

            lines.append(
                f"Occurrences: {warning['count']}"
            )

        for example in warning.get("examples", []):

            lines.extend([
                "",
                f"Line: {example['line']}",
                f"Position: {example['position']}",
                "Context:",
                example["context"]
            ])

        lines.append("")

    counts = Counter(
        warning["code"]
        for warning in warnings
    )

    lines.extend([
        "=" * 75,
        "WARNING SUMMARY",
        "=" * 75
    ])

    for code, count in counts.most_common():

        lines.append(f"{code:<35} {count}")

    output = "\n".join(lines)

    OUTPUT_FILE.write_text(
        output,
        encoding="utf-8"
    )

    print(output)

    print(f"\nReport saved: {OUTPUT_FILE}")


if __name__ == "__main__":

    main()
