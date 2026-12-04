
import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import requests
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT_DIR / "configs" / "corpus.json"
RAW_DIR = ROOT_DIR / "data" / "raw"
METADATA_DIR = ROOT_DIR / "data" / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)


def load_config():
    """Load the corpus configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def download_book(book, session):
    """Download an individual Project Gutenberg book."""

    book_id = book["id"]

    url = (
        f"https://www.gutenberg.org/cache/"
        f"epub/{book_id}/pg{book_id}.txt"
    )

    filename = f"gutenberg_{book_id}.txt"
    filepath = RAW_DIR / filename

    if filepath.exists():
        content = filepath.read_bytes()
        status = "already_exists"
    else:
        response = session.get(url, timeout=60)
        response.raise_for_status()

        content = response.content
        status = "downloaded"

    text = content.decode("utf-8-sig")

    if "<html" in text[:1000].lower():
        raise ValueError("Received HTML instead of plain text")

    if len(text.strip()) < 1000:
        raise ValueError("Downloaded text is unexpectedly short")

    if status == "downloaded":
        filepath.write_bytes(content)

    return {
        **book,
        "source": "Project Gutenberg",
        "source_url": url,
        "catalog_url": (
            f"https://www.gutenberg.org/ebooks/{book_id}"
        ),
        "filename": filename,
        "status": status,
        "file_size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "recorded_at": datetime.now(
            timezone.utc
        ).isoformat()
    }


def main():

    config = load_config()
    books = config["books"]

    metadata = []
    failed_books = []

    print("=" * 50)
    print("SOPHOS - Corpus Acquisition Pipeline")
    print("=" * 50)

    print(f"Dataset: {config['dataset_name']}")
    print(f"Version: {config['version']}")
    print(f"Total books: {len(books)}\n")

    with requests.Session() as session:

        for book in tqdm(books, desc="Acquiring books"):

            try:
                result = download_book(book, session)
                metadata.append(result)

                tqdm.write(
                    f"[OK] {book['title']} "
                    f"({result['status']})"
                )

            except (
                requests.RequestException,
                ValueError,
                OSError
            ) as error:

                failed_books.append({
                    **book,
                    "error": str(error)
                })

                tqdm.write(
                    f"[FAILED] {book['title']}: {error}"
                )

            time.sleep(2)

    output = {
        "dataset_name": config["dataset_name"],
        "version": config["version"],
        "successful_books": len(metadata),
        "failed_books": failed_books,
        "books": metadata
    }

    metadata_path = METADATA_DIR / "manifest.json"

    with open(
        metadata_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 50)
    print("ACQUISITION SUMMARY")
    print("=" * 50)

    print(f"Successful: {len(metadata)}")
    print(f"Failed: {len(failed_books)}")

    total_bytes = sum(
        book["file_size_bytes"]
        for book in metadata
    )

    print(f"Total size: {total_bytes / 1e6:.2f} MB")
    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
