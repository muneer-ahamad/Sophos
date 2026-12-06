
import argparse
import json

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

SOURCE_CONFIG = ROOT_DIR / "configs/sources_v2.json"

REQUIRED_FIELDS = {
    "id",
    "work_id",
    "gutenberg_id",
    "title",
    "author",
    "translator",
    "category",
    "filename",
    "is_collection"
}

VALID_CATEGORIES = {
    "mythology",
    "philosophy",
    "history",
    "drama",
    "biography",
    "fables",
    "other"
}


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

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


def validate_book(book):

    missing = REQUIRED_FIELDS - book.keys()

    if missing:

        raise ValueError(
            f"Missing fields: {sorted(missing)}"
        )

    if book["category"] not in VALID_CATEGORIES:

        raise ValueError(
            f"Invalid category: {book['category']}"
        )

    filename = book["filename"]

    if (
        Path(filename).name != filename
        or not filename.endswith(".txt")
    ):

        raise ValueError(
            f"Invalid filename: {filename}"
        )

    if (
        type(book["gutenberg_id"]) is not int
        or book["gutenberg_id"] <= 0
    ):

        raise ValueError("Invalid Gutenberg ID")


def register_sources(batch_path):

    sources = read_json(SOURCE_CONFIG)

    batch = read_json(batch_path)

    if sources["dataset_version"] != batch["dataset_version"]:

        raise ValueError("Dataset version mismatch")

    if sources["source"] != batch["source"]:

        raise ValueError("Source repository mismatch")

    existing_ids = {
        book["id"]: book
        for book in sources["books"]
    }

    existing_filenames = {
        book["filename"]
        for book in sources["books"]
    }

    existing_gutenberg_ids = {
        book["gutenberg_id"]
        for book in sources["books"]
    }

    added = 0
    skipped = 0

    print("=" * 60)
    print("SOPHOS - SOURCE REGISTRATION")
    print("=" * 60)

    print(
        f"Existing sources: {len(sources['books'])}"
    )

    print(
        f"Batch sources: {len(batch['books'])}"
    )

    for book in batch["books"]:

        validate_book(book)

        book_id = book["id"]

        if book_id in existing_ids:

            if existing_ids[book_id] != book:

                raise ValueError(
                    f"Conflicting metadata: {book_id}"
                )

            print(f"[SKIP] {book_id}")

            skipped += 1

            continue

        if book["filename"] in existing_filenames:

            raise ValueError(
                f"Duplicate filename: {book['filename']}"
            )

        if book["gutenberg_id"] in existing_gutenberg_ids:

            raise ValueError(
                f"Duplicate Gutenberg ID: "
                f"{book['gutenberg_id']}"
            )

        sources["books"].append(book)

        existing_ids[book_id] = book

        existing_filenames.add(book["filename"])

        existing_gutenberg_ids.add(
            book["gutenberg_id"]
        )

        added += 1

        print(f"[ADD] {book_id}")

    if added:

        write_json(SOURCE_CONFIG, sources)

    print("\n" + "=" * 60)
    print("REGISTRATION COMPLETED")
    print("=" * 60)

    print(f"Added: {added}")
    print(f"Skipped: {skipped}")
    print(f"Total sources: {len(sources['books'])}")


def main():

    parser = argparse.ArgumentParser(
        description="Register a new Sophos source batch"
    )

    parser.add_argument(
        "--batch",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    register_sources(args.batch)


if __name__ == "__main__":

    main()
