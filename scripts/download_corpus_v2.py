
import json
import time
import hashlib
import re

from pathlib import Path
from datetime import datetime, timezone

import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT_DIR = Path(__file__).resolve().parents[1]

SOURCE_CONFIG = ROOT_DIR / "configs/sources_v2.json"
CORPUS_CONFIG = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"
METADATA_DIR = ROOT_DIR / "data/v2/metadata"

REPORT_PATH = METADATA_DIR / "acquisition_report.json"

DOWNLOAD_DELAY = 3
TIMEOUT = 60


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temporary.replace(path)


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def create_session():

    session = requests.Session()

    retries = Retry(
        total=3,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True
    )

    session.mount(
        "https://",
        HTTPAdapter(max_retries=retries)
    )

    session.headers.update({
        "User-Agent": "Sophos-Corpus-Research/0.2.0"
    })

    return session


def get_download_url(gutenberg_id):

    return (
        "https://www.gutenberg.org/cache/epub/"
        f"{gutenberg_id}/pg{gutenberg_id}.txt"
    )


def validate_text(data, expected_title):

    if len(data) < 1000:

        raise ValueError("Downloaded file is too small")

    text = data.decode("utf-8-sig", errors="strict")

    header = text[:10000]

    if re.search(
        r"<(?:!DOCTYPE\s+html|html\b)",
        header,
        flags=re.IGNORECASE
    ):

        raise ValueError("Received HTML instead of plain text")

    if not re.search(
        r"\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        flags=re.IGNORECASE
    ):

        raise ValueError("Missing Gutenberg start marker")

    if not re.search(
        r"\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        flags=re.IGNORECASE
    ):

        raise ValueError("Missing Gutenberg end marker")

    def normalize(value):

        return re.sub(
            r"[\W_]+",
            " ",
            value.casefold()
        ).strip()

    if normalize(expected_title) not in normalize(header):

        raise ValueError("Expected title not found in header")

    return text


def download_book(session, book):

    url = get_download_url(book["gutenberg_id"])

    response = session.get(
        url,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.content

    validate_text(data, book["title"])

    return data, response.url


def build_metadata(book, data, download_url):

    return {
        **book,
        "source": "Project Gutenberg",
        "source_url": (
            "https://www.gutenberg.org/ebooks/"
            f"{book['gutenberg_id']}"
        ),
        "download_url": download_url,
        "publication_year": None,
        "copyright_status": "public_domain_US",
        "acquisition_method": "automated",
        "previously_edited": False,
        "verified": False,
        "catalogue_verified": True,
        "language": "en",
        "encoding": "utf-8",
        "raw_bytes": len(data),
        "raw_sha256": sha256(data),
        "acquired_at": datetime.now(
            timezone.utc
        ).isoformat()
    }


def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sources = read_json(SOURCE_CONFIG)
    corpus = read_json(CORPUS_CONFIG)

    if sources["dataset_version"] != corpus["version"]:

        raise ValueError("Dataset version mismatch")

    registered = {
        book["id"]: book
        for book in corpus["books"]
    }

    known_hashes = {}

    for path in RAW_DIR.glob("*.txt"):

        known_hashes[sha256(path.read_bytes())] = path.name

    report = {
        "dataset_version": corpus["version"],
        "downloaded": [],
        "skipped": [],
        "failed": []
    }

    print("=" * 60)
    print("SOPHOS - CORPUS V2 ACQUISITION")
    print("=" * 60)

    print(f"Existing registered books: {len(registered)}")
    print(f"Requested sources: {len(sources['books'])}")

    with create_session() as session:

        for book in sources["books"]:

            book_id = book["id"]

            filename = book["filename"]

            if Path(filename).name != filename:

                raise ValueError("Invalid source filename")

            filepath = RAW_DIR / filename

            print(f"\nProcessing: {book['title']}")

            try:

                if book_id in registered:

                    existing = registered[book_id]

                    if existing["filename"] != filename:

                        raise ValueError("Filename mismatch")

                    if not filepath.is_file():

                        raise ValueError(
                            "Registered file is missing"
                        )

                    expected_hash = existing.get("raw_sha256")

                    if expected_hash and (
                        sha256(filepath.read_bytes())
                        != expected_hash
                    ):

                        raise ValueError("File hash mismatch")

                    print("[SKIP] Already registered")

                    report["skipped"].append({
                        "id": book_id,
                        "reason": "already_registered"
                    })

                    continue

                if filepath.exists():

                    raise ValueError(
                        "Unregistered file already exists. "
                        "Manual inspection required."
                    )

                data, download_url = download_book(
                    session,
                    book
                )

                digest = sha256(data)

                if digest in known_hashes:

                    raise ValueError(
                        "Duplicate content: "
                        + known_hashes[digest]
                    )

                metadata = build_metadata(
                    book,
                    data,
                    download_url
                )

                temporary = filepath.with_suffix(".part")

                temporary.write_bytes(data)

                temporary.replace(filepath)

                corpus["books"].append(metadata)

                write_json(CORPUS_CONFIG, corpus)

                registered[book_id] = metadata

                known_hashes[digest] = filename

                report["downloaded"].append(metadata)

                print(f"[OK] Saved: {filename}")
                print(f"Size: {len(data):,} bytes")
                print(f"SHA-256: {digest}")

            except (
                requests.RequestException,
                ValueError,
                OSError
            ) as error:

                print(f"[FAILED] {error}")

                report["failed"].append({
                    "id": book_id,
                    "title": book["title"],
                    "error": str(error)
                })

            finally:

                time.sleep(DOWNLOAD_DELAY)

    report["summary"] = {
        "downloaded": len(report["downloaded"]),
        "skipped": len(report["skipped"]),
        "failed": len(report["failed"]),
        "total_registered": len(corpus["books"])
    }

    write_json(REPORT_PATH, report)

    print("\n" + "=" * 60)
    print("ACQUISITION COMPLETED")
    print("=" * 60)

    print(
        json.dumps(
            report["summary"],
            indent=4
        )
    )

    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":

    main()
