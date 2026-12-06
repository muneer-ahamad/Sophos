
import re

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CLEANED_DIR = ROOT_DIR / "data/v2/cleaned"

OUTPUT_FILE = (
    ROOT_DIR
    / "data/v2/metadata/document_boundaries.txt"
)


TARGETS = [
    "plato_republic.txt",
    "homer_odyssey.txt",
    "hesiod_homerica_collection.txt"
]


HEADING_PATTERN = re.compile(
    r"^(?:"
    r"INTRODUCTION\b|"
    r"ANALYSIS\b|"
    r"PREFACE\b|"
    r"BOOK\s+[IVXLCDM\d]+\b|"
    r"THE REPUBLIC\b|"
    r"THE ODYSSEY\b|"
    r"THEOGONY\b|"
    r"WORKS AND DAYS\b|"
    r"THE SHIELD\b|"
    r"HOMERIC HYMNS\b|"
    r"FRAGMENTS\b|"
    r"PERSONS OF THE DIALOGUE\b"
    r")",
    re.IGNORECASE
)


def main():

    output = []

    for filename in TARGETS:

        path = CLEANED_DIR / filename

        text = path.read_text(encoding="utf-8-sig")

        lines = text.split("\n")

        output.extend([
            "=" * 75,
            filename,
            f"Total lines: {len(lines)}",
            "=" * 75,
            "",
            "DOCUMENT START:",
            ""
        ])

        for index, line in enumerate(lines[:25], 1):

            output.append(f"{index:>6}: {line}")

        output.extend([
            "",
            "POTENTIAL SECTION HEADINGS:",
            ""
        ])

        for index, line in enumerate(lines):

            stripped = line.strip()

            if not stripped:
                continue

            if len(stripped) > 120:
                continue

            if not HEADING_PATTERN.match(stripped):
                continue

            output.append(
                f"\n--- Line {index + 1} ---"
            )

            start = max(0, index - 2)

            end = min(len(lines), index + 9)

            for i in range(start, end):

                output.append(
                    f"{i + 1:>6}: {lines[i]}"
                )

        output.append("")

    OUTPUT_FILE.write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    print(f"Report saved: {OUTPUT_FILE}")


if __name__ == "__main__":

    main()
