
import re
import json
import hashlib
import unicodedata
from pathlib import Path

from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT_DIR / "configs" / "corpus.json"
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METADATA_DIR = ROOT_DIR / "data" / "metadata"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)


def normalize_unicode(text):

    text = unicodedata.normalize("NFC", text)

    replacements = {
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u00ad": ""
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def normalize_whitespace(text):

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # Remove trailing whitespace
    text = re.sub(
        r"[ \t]+$",
        "",
        text,
        flags=re.MULTILINE
    )

    # Limit excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def validate_text(text):

    if len(text) < 1000:
        raise ValueError("Document is unexpectedly short")

    suspicious_patterns = [
        "project gutenberg license",
        "start of the project gutenberg ebook",
        "end of the project gutenberg ebook",
        "welcome to the world of free plain vanilla",
        "digitized by the internet archive"
    ]

    warnings = []

    for pattern in suspicious_patterns:
        if pattern in text.lower():
            warnings.append(
                f"Possible boilerplate: {pattern}"
            )

    return warnings


def calculate_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main():

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    documents = []
    rejected = []
    seen_hashes = set()

    print("=" * 50)
    print("SOPHOS - Corpus Preprocessing Pipeline")
    print("=" * 50)

    for book in tqdm(
        config["books"],
        desc="Processing books"
    ):

        try:

            filename = book.get(
                "filename",
                f"gutenberg_{book['id']}.txt"
            )

            filepath = RAW_DIR / filename

            raw_text = filepath.read_text(
                encoding="utf-8-sig"
            )

            text = normalize_unicode(raw_text)
            text = normalize_whitespace(text)

            warnings = validate_text(text)

            text_hash = calculate_hash(text)

            if text_hash in seen_hashes:
                raise ValueError("Exact duplicate detected")

            seen_hashes.add(text_hash)

            document = {
                "id": str(book["id"]),
                "title": book["title"],
                "author": book["author"],
                "translator": book.get("translator"),
                "category": book["category"],
                "language": config["language"],
                "source": "Internet Archive",
                "source_url": book.get("source_url"),
                "filename": filename,
                "raw_characters": len(raw_text),
                "clean_characters": len(text),
                "word_count": len(text.split()),
                "raw_sha256": hashlib.sha256(
                    filepath.read_bytes()
                ).hexdigest(),
                "clean_sha256": text_hash,
                "warnings": warnings,
                "text": text
            }

            documents.append(document)

            tqdm.write(
                f"[OK] {book['title']} | "
                f"{document['word_count']:,} words"
            )

            for warning in warnings:
                tqdm.write(f"  [WARNING] {warning}")

        except (ValueError, OSError) as error:

            rejected.append({
                "id": book["id"],
                "title": book["title"],
                "error": str(error)
            })

            tqdm.write(
                f"[REJECTED] {book['title']}: {error}"
            )

    output_path = PROCESSED_DIR / "corpus.jsonl"

    with output_path.open(
        "w", encoding="utf-8"
    ) as file:

        for document in documents:

            file.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

    report = {
        "dataset_version": config["version"],
        "accepted_documents": len(documents),
        "rejected_documents": rejected,
        "documents_with_warnings": sum(
            bool(doc["warnings"]) for doc in documents
        ),
        "raw_characters": sum(
            doc["raw_characters"] for doc in documents
        ),
        "clean_characters": sum(
            doc["clean_characters"] for doc in documents
        ),
        "total_words": sum(
            doc["word_count"] for doc in documents
        )
    }

    report_path = METADATA_DIR / "cleaning_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("PREPROCESSING SUMMARY")
    print("=" * 50)

    print(f"Accepted: {len(documents)}")
    print(f"Rejected: {len(rejected)}")
    print(
        f"Documents with warnings: "
        f"{report['documents_with_warnings']}"
    )
    print(f"Total words: {report['total_words']:,}")
    print(
        f"Total characters: "
        f"{report['clean_characters']:,}"
    )

    print(f"Corpus saved to: {output_path}")
    print(f"Report saved to: {report_path}")

    if rejected:
        raise SystemExit("Some documents were rejected.")

    if report["documents_with_warnings"]:
        raise SystemExit("Review warnings before training.")


if __name__ == "__main__":
    main()
