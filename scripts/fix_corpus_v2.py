
import re
import json
import hashlib
import shutil

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = ROOT_DIR / "data/v2/cleaned"

BACKUP_DIR = ROOT_DIR / "data/v2/cleaned_backup"

REPORT_FILE = (
    ROOT_DIR / "data/v2/metadata/correction_report.json"
)


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def fix_symposium(text):

    corrections = {}

    # Repair words broken across scanned lines.
    text, count = re.subn(
        r"(?<=\w)¬[ \t]*\r?\n[ \t]*(?=\w)",
        "",
        text
    )

    corrections["broken_words_repaired"] = count

    # Remove the confirmed stray vertical bar.
    text, count = re.subn(
        r"(?m)^[ \t]*\|[ \t]+(?=fair, fine, and noble)",
        "",
        text
    )

    corrections["stray_bars_removed"] = count

    # Remove the two identified caret artifacts.
    text, count1 = re.subn(
        r"(?<=incorrectly)\^",
        "",
        text
    )

    text, count2 = re.subn(
        r"(?<=2 )\^(?= But, blessed one)",
        "",
        text
    )

    corrections["carets_removed"] = count1 + count2

    corrections["remaining_scan_markers"] = text.count("¬")

    return text, corrections


def main():

    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = "plato_symposium.txt"

    path = CLEANED_DIR / filename

    backup_path = BACKUP_DIR / filename

    original_data = path.read_bytes()

    original_text = original_data.decode("utf-8-sig")

    corrected_text, corrections = fix_symposium(
        original_text
    )

    corrected_data = corrected_text.encode("utf-8")

    # Preserve the original manually cleaned version.
    if not backup_path.exists():

        shutil.copy2(path, backup_path)

    report = {
        "document": filename,

        "original_sha256": sha256(original_data),

        "corrected_sha256": sha256(corrected_data),

        "original_words": len(original_text.split()),

        "corrected_words": len(corrected_text.split()),

        "corrections": corrections,

        "changed": original_text != corrected_text
    }

    if original_text != corrected_text:

        temporary = path.with_suffix(".tmp")

        temporary.write_bytes(corrected_data)

        temporary.replace(path)

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("=" * 65)
    print("SOPHOS - TARGETED CORPUS CORRECTIONS")
    print("=" * 65)

    print(json.dumps(report, indent=4))

    print("\nCORRECTIONS COMPLETED")


if __name__ == "__main__":

    main()
