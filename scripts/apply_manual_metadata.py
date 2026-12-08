
import json
import hashlib
import shutil

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CONFIG_FILE = ROOT_DIR / "configs/corpus_v2.json"

RAW_DIR = ROOT_DIR / "data/v2/raw"

METADATA_DIR = ROOT_DIR / "data/v2/metadata"

INSPECTION_FILE = (
    METADATA_DIR / "manual_source_inspection.json"
)

REPORT_FILE = (
    METADATA_DIR / "manual_metadata_update.json"
)

BACKUP_FILE = (
    METADATA_DIR / "corpus_v2_before_manual_update.json"
)


REVIEWED_METADATA = {
    "homer_iliad": {
        "translator": "Samuel Butler",
        "translator_evidence": "inferred_textual_match",
        "is_collection": False,
        "replacement_required": False
    },

    "homer_odyssey": {
        "translator": "S. H. Butcher and Andrew Lang",
        "translator_evidence": "inferred_textual_match",
        "is_collection": False,
        "replacement_required": False
    },

    "plato_republic": {
        "translator": "Benjamin Jowett",
        "translator_evidence": "inferred_textual_match",
        "is_collection": False,
        "replacement_required": False
    },

    "plato_apology": {
        "translator": "Benjamin Jowett",
        "translator_evidence": "explicit_credit",
        "is_collection": False,
        "replacement_required": False
    },

    "plato_symposium": {
        "translator": "Seth Benardete",
        "translator_evidence": "explicit_credit",
        "is_collection": False,
        "replacement_required": True
    },

    "aesop_fables": {
        "translator": "Joseph Jacobs",
        "translator_evidence": "inferred_textual_match",
        "is_collection": True,
        "replacement_required": False
    }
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
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def update_document(book, inspection):

    document_id = book["id"]

    reviewed = REVIEWED_METADATA[document_id]

    if book["filename"] != inspection["filename"]:

        raise ValueError(
            f"Filename mismatch: {document_id}"
        )

    raw_data = (
        RAW_DIR / book["filename"]
    ).read_bytes()

    actual_hash = hashlib.sha256(
        raw_data
    ).hexdigest()

    if actual_hash != inspection["raw_sha256"]:

        raise ValueError(
            f"Raw fingerprint mismatch: {document_id}"
        )

    registered_hash = book.get("raw_sha256")

    if registered_hash and registered_hash != actual_hash:

        raise ValueError(
            f"Registered hash mismatch: {document_id}"
        )

    old_translator = book.get("translator")

    book["translator"] = reviewed["translator"]

    book["translator_evidence"] = (
        reviewed["translator_evidence"]
    )

    book["translator_credit_found"] = (
        reviewed["translator_evidence"]
        == "explicit_credit"
    )

    book["language"] = "en"

    book["encoding"] = "utf-8"

    book["is_collection"] = reviewed["is_collection"]

    book["raw_sha256"] = actual_hash

    book["raw_bytes"] = len(raw_data)

    book["raw_fingerprint_origin"] = (
        "retrospective_local_registration"
    )

    book["metadata_review_status"] = (
        "reviewed_incomplete"
    )

    book["metadata_verification_method"] = (
        "local_textual_evidence"
    )

    book["provenance_status"] = "unverified"

    book["copyright_status"] = "unverified"

    book["copyright_verified"] = False

    book["verified"] = False

    book["replacement_required"] = (
        reviewed["replacement_required"]
    )

    # Conservative eligibility policy:
    # do not train on unverified manual editions.
    book["training_eligible"] = False

    if book["replacement_required"]:

        book["replacement_reason"] = (
            "Modern translation with unverified rights"
        )

    return {
        "id": document_id,

        "previous_translator": old_translator,

        "translator": book["translator"],

        "translator_evidence": (
            book["translator_evidence"]
        ),

        "raw_sha256": actual_hash,

        "is_collection": book["is_collection"],

        "replacement_required": (
            book["replacement_required"]
        ),

        "training_eligible": (
            book["training_eligible"]
        )
    }


def main():

    config = read_json(CONFIG_FILE)

    inspection = read_json(INSPECTION_FILE)

    if (
        config["version"]
        != inspection["dataset_version"]
    ):

        raise ValueError("Dataset version mismatch")

    books = [
        book for book in config["books"]
        if book.get("acquisition_method") == "manual"
    ]

    inspected = {
        document["id"]: document
        for document in inspection["documents"]
    }

    expected_ids = set(REVIEWED_METADATA)

    if len(inspected) != len(inspection["documents"]):

        raise ValueError("Duplicate inspection IDs")

    if len(books) != len(expected_ids):

        raise ValueError("Unexpected manual document count")

    if {book["id"] for book in books} != expected_ids:

        raise ValueError("Manual document coverage mismatch")

    if set(inspected) != expected_ids:

        raise ValueError("Inspection coverage mismatch")

    updates = []

    print("=" * 75)
    print("SOPHOS - MANUAL METADATA UPDATE")
    print("=" * 75)

    for book in books:

        result = update_document(
            book,
            inspected[book["id"]]
        )

        updates.append(result)

        print(f"\n{book['id']}")

        print(
            f"  Translator: {result['translator']}"
        )

        print(
            f"  Evidence: {result['translator_evidence']}"
        )

        print(
            f"  Collection: {result['is_collection']}"
        )

        print(
            "  Replacement required:",
            result["replacement_required"]
        )

    if not BACKUP_FILE.exists():

        shutil.copy2(
            CONFIG_FILE,
            BACKUP_FILE
        )

    report = {
        "dataset_version": config["version"],

        "documents_updated": len(updates),

        "fingerprints_registered": len(updates),

        "explicit_translator_credits": sum(
            item["translator_evidence"]
            == "explicit_credit"
            for item in updates
        ),

        "inferred_translators": sum(
            item["translator_evidence"]
            == "inferred_textual_match"
            for item in updates
        ),

        "replacement_required": [
            item["id"]
            for item in updates
            if item["replacement_required"]
        ],

        "updates": updates
    }

    write_json(CONFIG_FILE, config)

    write_json(REPORT_FILE, report)

    print("\n" + "=" * 75)
    print("UPDATE SUMMARY")
    print("=" * 75)

    print(
        "Documents updated:",
        report["documents_updated"]
    )

    print(
        "Fingerprints registered:",
        report["fingerprints_registered"]
    )

    print(
        "Explicit translator credits:",
        report["explicit_translator_credits"]
    )

    print(
        "Inferred translators:",
        report["inferred_translators"]
    )

    print(
        "Replacement required:",
        report["replacement_required"]
    )

    print(f"Report: {REPORT_FILE}")

    print("\nMANUAL METADATA UPDATE COMPLETED")


if __name__ == "__main__":

    main()
