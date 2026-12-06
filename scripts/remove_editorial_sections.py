
import json
import shutil
import hashlib

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = ROOT_DIR / "data/v2/cleaned"
BACKUP_DIR = ROOT_DIR / "data/v2/cleaned_backup"

REPORT_FILE = (
    ROOT_DIR
    / "data/v2/metadata/editorial_removal_report.json"
)


RULES = [
    {
        "filename": "plato_republic.txt",
        "expected_lines": 24285,
        "start_line": 5,
        "end_line": 8451,
        "start_marker": "INTRODUCTION AND ANALYSIS.",
        "next_marker": "THE REPUBLIC."
    },
    {
        "filename": "homer_odyssey.txt",
        "expected_lines": 14949,
        "start_line": 4,
        "end_line": 509,
        "start_marker": "INTRODUCTION",
        "next_marker": "The Odyssey"
    }
]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def prepare_correction(rule):

    path = CLEANED_DIR / rule["filename"]

    original_data = path.read_bytes()

    text = path.read_text(encoding="utf-8-sig")
    lines = text.split("\n")

    start = rule["start_line"] - 1
    end = rule["end_line"]

    # Safety checks: abort if the source has changed.
    if len(lines) != rule["expected_lines"]:
        raise ValueError(
            f"Line count mismatch: {path.name}"
        )

    if lines[start].strip() != rule["start_marker"]:
        raise ValueError(
            f"Start marker mismatch: {path.name}"
        )

    if lines[end].strip() != rule["next_marker"]:
        raise ValueError(
            f"End marker mismatch: {path.name}"
        )

    removed_text = "\n".join(lines[start:end])

    # Preserve the original title and author.
    corrected_text = (
        "\n".join(lines[:start]).strip()
        + "\n\n"
        + "\n".join(lines[end:]).lstrip("\n")
    )

    corrected_data = corrected_text.encode("utf-8")

    report = {
        "filename": path.name,
        "removed_start_line": rule["start_line"],
        "removed_end_line": rule["end_line"],
        "original_words": len(text.split()),
        "removed_words": len(removed_text.split()),
        "remaining_words": len(corrected_text.split()),
        "original_sha256": sha256(original_data),
        "corrected_sha256": sha256(corrected_data)
    }

    if (
        report["original_words"]
        != report["removed_words"]
        + report["remaining_words"]
    ):
        raise ValueError("Word accounting mismatch")

    return path, corrected_data, report


def main():

    print("=" * 70)
    print("SOPHOS - EDITORIAL SECTION REMOVAL")
    print("=" * 70)

    # Validate every document before modifying any.
    corrections = [
        prepare_correction(rule)
        for rule in RULES
    ]

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    reports = []

    for path, corrected_data, report in corrections:

        backup_path = BACKUP_DIR / path.name

        if not backup_path.exists():
            shutil.copy2(path, backup_path)

        temporary = path.with_suffix(".tmp")

        temporary.write_bytes(corrected_data)
        temporary.replace(path)

        reports.append(report)

        print(f"\nDocument: {path.name}")
        print(
            f"Original words: "
            f"{report['original_words']:,}"
        )
        print(
            f"Removed words: "
            f"{report['removed_words']:,}"
        )
        print(
            f"Remaining words: "
            f"{report['remaining_words']:,}"
        )

    total_removed = sum(
        r["removed_words"] for r in reports
    )

    result = {
        "dataset_version": "0.2.0",
        "documents_corrected": len(reports),
        "total_words_removed": total_removed,
        "documents": reports,
        "deferred": [
            {
                "filename": "hesiod_homerica_collection.txt",
                "reason": "Unverified editorial end boundary"
            }
        ]
    }

    REPORT_FILE.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print(f"Documents corrected: {len(reports)}")
    print(f"Total words removed: {total_removed:,}")
    print(f"Report saved: {REPORT_FILE}")
    print("EDITORIAL REMOVAL COMPLETED")


if __name__ == "__main__":
    main()
