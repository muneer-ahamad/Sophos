
import json
import hashlib
from pathlib import Path
from itertools import combinations


ROOT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
METADATA_DIR = ROOT_DIR / "data" / "metadata"

CORPUS_PATH = PROCESSED_DIR / "corpus.jsonl"
CONFIG_PATH = ROOT_DIR / "configs" / "split.json"

SPLIT_NAMES = ["train", "val", "test"]


def load_corpus():

    documents = {}

    with CORPUS_PATH.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            doc = json.loads(line)
            doc_id = str(doc["id"])

            if doc_id in documents:
                raise ValueError(
                    f"Duplicate document ID: {doc_id}"
                )

            documents[doc_id] = doc

    return documents


def load_config():

    return json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )


def validate_splits(config, documents):

    split_ids = {}

    for name in SPLIT_NAMES:

        ids = [str(i) for i in config[name]]

        if not ids:
            raise ValueError(f"{name} split is empty")

        if len(ids) != len(set(ids)):
            raise ValueError(
                f"Duplicate IDs inside {name}"
            )

        split_ids[name] = set(ids)

    # Check for overlapping document IDs
    for first, second in combinations(SPLIT_NAMES, 2):

        overlap = split_ids[first] & split_ids[second]

        if overlap:
            raise ValueError(
                f"Data leakage between {first} "
                f"and {second}: {overlap}"
            )

    assigned_ids = set.union(*split_ids.values())
    corpus_ids = set(documents)

    missing = corpus_ids - assigned_ids
    unknown = assigned_ids - corpus_ids

    if missing:
        raise ValueError(
            f"Unassigned documents: {missing}"
        )

    if unknown:
        raise ValueError(
            f"Unknown document IDs: {unknown}"
        )

    # Check exact content overlap
    split_hashes = {}

    for name in SPLIT_NAMES:

        split_hashes[name] = {
            hashlib.sha256(
                documents[doc_id]["text"].encode("utf-8")
            ).hexdigest()
            for doc_id in split_ids[name]
        }

    for first, second in combinations(SPLIT_NAMES, 2):

        if split_hashes[first] & split_hashes[second]:

            raise ValueError(
                f"Identical documents found in "
                f"{first} and {second}"
            )

    print("[OK] No document ID overlap")
    print("[OK] No exact document content overlap")
    print("[OK] All documents assigned")


def export_split(name, ids, documents):

    selected = [
        documents[str(doc_id)]
        for doc_id in ids
    ]

    # Separate individual books with blank lines
    text = "\n\n".join(
        doc["text"] for doc in selected
    )

    output_path = PROCESSED_DIR / f"{name}.txt"

    output_path.write_bytes(
        text.encode("utf-8")
    )

    jsonl_path = PROCESSED_DIR / f"{name}.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as file:

        for doc in selected:

            file.write(
                json.dumps(
                    doc,
                    ensure_ascii=False
                ) + "\n"
            )

    return {
        "documents": len(selected),
        "titles": [
            doc["title"] for doc in selected
        ],
        "document_ids": [
            str(doc["id"]) for doc in selected
        ],
        "characters": len(text),
        "words": len(text.split()),
        "unique_characters": len(set(text)),
        "sha256": hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest(),
        "text_file": output_path.name,
        "jsonl_file": jsonl_path.name
    }


def main():

    documents = load_corpus()
    config = load_config()

    print("=" * 60)
    print("SOPHOS - DATASET SPLITTING")
    print("=" * 60)

    validate_splits(config, documents)

    report = {
        "dataset_version": config["dataset_version"],
        "strategy": config["strategy"],
        "splits": {}
    }

    for name in SPLIT_NAMES:

        report["splits"][name] = export_split(
            name,
            config[name],
            documents
        )

    total_words = sum(
        split["words"]
        for split in report["splits"].values()
    )

    for name, split in report["splits"].items():

        split["word_percentage"] = round(
            split["words"] / total_words * 100,
            2
        )

        print(f"\n{name.upper()} SET")
        print("-" * 40)

        for title in split["titles"]:
            print(f"  - {title}")

        print(f"Words: {split['words']:,}")
        print(f"Characters: {split['characters']:,}")
        print(
            f"Percentage: "
            f"{split['word_percentage']}%"
        )

    # Check characters absent from the training set
    train_chars = set(
        (PROCESSED_DIR / "train.txt").read_text(
            encoding="utf-8"
        )
    )

    report["training_vocabulary_size"] = len(
        train_chars
    )

    report["unseen_characters"] = {}

    for name in ["val", "test"]:

        text = (
            PROCESSED_DIR / f"{name}.txt"
        ).read_text(encoding="utf-8")

        unseen = sorted(set(text) - train_chars)

        report["unseen_characters"][name] = unseen

        print(
            f"\nUnseen characters in {name}: "
            f"{repr(unseen)}"
        )

    report_path = (
        METADATA_DIR / "split_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("DATASET SPLITTING COMPLETED")
    print("=" * 60)

    print(f"Total words: {total_words:,}")
    print(
        f"Training vocabulary size: "
        f"{len(train_chars)}"
    )

    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
