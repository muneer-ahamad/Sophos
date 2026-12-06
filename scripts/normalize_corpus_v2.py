
import sys
import json
import hashlib
import time

from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.data.normalization import normalize_text


CORPUS_CONFIG = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

CLEANED_DIR = ROOT_DIR / "data/v2/cleaned"

PROCESSED_DIR = ROOT_DIR / "data/v2/processed"

METADATA_DIR = ROOT_DIR / "data/v2/metadata"

OUTPUT_FILE = PROCESSED_DIR / "corpus.jsonl"

REPORT_FILE = (
    METADATA_DIR / "normalization_report.json"
)


def sha256(data: bytes) -> str:

    return hashlib.sha256(data).hexdigest()


def write_json_atomic(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    temporary.replace(path)


def process_document(book, dataset_version):

    raw_path = RAW_DIR / book["filename"]

    cleaned_path = CLEANED_DIR / book["filename"]

    if not raw_path.is_file():

        raise FileNotFoundError(raw_path)

    if not cleaned_path.is_file():

        raise FileNotFoundError(cleaned_path)

    raw_data = raw_path.read_bytes()

    raw_hash = sha256(raw_data)

    expected_hash = book.get("raw_sha256")

    if expected_hash and raw_hash != expected_hash:

        raise ValueError(
            f"Raw file hash mismatch: {book['id']}"
        )

    cleaned_data = cleaned_path.read_bytes()

    original_text = cleaned_data.decode(
        "utf-8-sig",
        errors="strict"
    )

    normalized_text = normalize_text(original_text)

    if not normalized_text.strip():

        raise ValueError(
            f"Empty document: {book['id']}"
        )

    if normalize_text(normalized_text) != normalized_text:

        raise ValueError(
            f"Normalization is not idempotent: {book['id']}"
        )

    is_collection = book.get("is_collection", False)

    original_words = len(original_text.split())

    normalized_words = len(normalized_text.split())

    record = {
        **book,

        "dataset_version": dataset_version,

        "language": book.get("language", "en"),

        "is_collection": is_collection,

        "document_type": (
            "collection"
            if is_collection
            else "standalone"
        ),

        "raw_sha256": raw_hash,

        "cleaned_sha256": sha256(cleaned_data),

        "normalized_sha256": sha256(
            normalized_text.encode("utf-8")
        ),

        "manually_cleaned": True,

        "normalized": True,

        "normalization_version": "1.0.0",

        "characters": len(normalized_text),

        "word_count": normalized_words,

        "text": normalized_text
    }

    statistics = {
        "id": book["id"],

        "filename": book["filename"],

        "category": book["category"],

        "is_collection": is_collection,

        "original_characters": len(original_text),

        "normalized_characters": len(normalized_text),

        "characters_removed": (
            len(original_text) - len(normalized_text)
        ),

        "original_words": original_words,

        "normalized_words": normalized_words,

        "word_count_difference": (
            original_words - normalized_words
        ),

        "raw_hash_verified": expected_hash is not None,

        "text_changed": original_text != normalized_text,

        "normalized_sha256": record["normalized_sha256"]
    }

    return record, statistics


def main():

    start_time = time.perf_counter()

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = json.loads(
        CORPUS_CONFIG.read_text(encoding="utf-8")
    )

    dataset_version = config["version"]

    books = config["books"]

    ids = [book["id"] for book in books]

    filenames = [book["filename"] for book in books]

    if len(ids) != len(set(ids)):

        raise ValueError("Duplicate document IDs")

    if len(filenames) != len(set(filenames)):

        raise ValueError("Duplicate filenames")

    available_files = {
        path.name
        for path in CLEANED_DIR.glob("*.txt")
    }

    missing_files = set(filenames) - available_files

    unexpected_files = available_files - set(filenames)

    if missing_files or unexpected_files:

        raise ValueError(
            f"Missing files: {sorted(missing_files)}\n"
            f"Unexpected files: {sorted(unexpected_files)}"
        )

    print("=" * 75)
    print("SOPHOS - CORPUS V2 NORMALIZATION")
    print("=" * 75)

    print(f"Dataset version: {dataset_version}")
    print(f"Registered documents: {len(books)}")

    statistics = []

    categories = Counter()

    collection_count = 0

    temporary_output = OUTPUT_FILE.with_suffix(".tmp")

    try:

        with temporary_output.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as output:

            for index, book in enumerate(books, start=1):

                record, stats = process_document(
                    book,
                    dataset_version
                )

                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                statistics.append(stats)

                categories[book["category"]] += (
                    record["word_count"]
                )

                collection_count += int(
                    record["is_collection"]
                )

                print(
                    f"[{index:02d}/{len(books)}] "
                    f"{book['id']:<38} "
                    f"{record['word_count']:>10,} words"
                )

        temporary_output.replace(OUTPUT_FILE)

    except Exception:

        temporary_output.unlink(missing_ok=True)

        raise

    original_characters = sum(
        s["original_characters"]
        for s in statistics
    )

    normalized_characters = sum(
        s["normalized_characters"]
        for s in statistics
    )

    original_words = sum(
        s["original_words"]
        for s in statistics
    )

    normalized_words = sum(
        s["normalized_words"]
        for s in statistics
    )

    changed_documents = sum(
        s["text_changed"]
        for s in statistics
    )

    verified_hashes = sum(
        s["raw_hash_verified"]
        for s in statistics
    )

    elapsed = time.perf_counter() - start_time

    report = {
        "dataset_version": dataset_version,

        "normalization_version": "1.0.0",

        "documents": len(statistics),

        "collections": collection_count,

        "standalone_documents": (
            len(statistics) - collection_count
        ),

        "documents_changed": changed_documents,

        "raw_hashes_verified": verified_hashes,

        "original_characters": original_characters,

        "normalized_characters": normalized_characters,

        "character_count_difference": (
            original_characters - normalized_characters
        ),

        "original_words": original_words,

        "normalized_words": normalized_words,

        "word_count_difference": (
            original_words - normalized_words
        ),

        "category_word_counts": dict(categories),

        "output_sha256": sha256(
            OUTPUT_FILE.read_bytes()
        ),

        "processing_seconds": elapsed,

        "document_statistics": statistics
    }

    write_json_atomic(REPORT_FILE, report)

    print("\n" + "=" * 75)
    print("NORMALIZATION COMPLETED")
    print("=" * 75)

    for key, value in report.items():

        if key in {
            "document_statistics",
            "category_word_counts"
        }:

            continue

        print(f"{key}: {value}")

    print(f"\nCorpus: {OUTPUT_FILE}")

    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":

    main()
