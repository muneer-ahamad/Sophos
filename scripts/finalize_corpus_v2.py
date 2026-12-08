
import json
import re
import random
import hashlib

from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/v2/processed"
METADATA = ROOT / "data/v2/metadata"

CORPUS_FILE = PROCESSED / "corpus.jsonl"

SEED = 42

# Provisional research corpus.
# This is not a worldwide copyright clearance.
ALLOWED_SOURCE = "Project Gutenberg"

SPLIT_RATIOS = {
    "train": 0.90,
    "val": 0.05,
    "test": 0.05
}


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_corpus():

    with CORPUS_FILE.open(
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def word_shingles(text, size=5):

    words = re.findall(
        r"\w+", text.casefold()
    )

    return {
        hash(tuple(words[i:i + size]))
        for i in range(len(words) - size + 1)
    }


def jaccard_similarity(a, b):

    union_size = len(a) + len(b) - len(a & b)

    if union_size == 0:
        return 0.0

    return len(a & b) / union_size


def filter_documents(documents):

    accepted = []
    excluded = []
    seen_hashes = set()
    seen_ids = set()

    for doc in documents:

        document_id = doc["id"]

        if document_id in seen_ids:
            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        seen_ids.add(document_id)

        text = doc["text"]

        digest = sha256(text)

        if digest != doc["normalized_sha256"]:
            raise ValueError(
                f"Hash mismatch: {document_id}"
            )

        reason = None

        if doc.get("training_eligible") is False:
            reason = "training_ineligible"

        elif doc.get("source") != ALLOWED_SOURCE:
            reason = "unverified_source"

        elif doc.get("header_verified") is not True:
            reason = "header_not_verified"

        elif doc.get("copyright_status") != "public_domain_US":
            reason = "rights_status_unconfirmed"

        elif digest in seen_hashes:
            reason = "exact_duplicate"

        elif not text.strip():
            reason = "empty_document"

        if reason:

            excluded.append({
                "id": document_id,
                "reason": reason
            })

            continue

        seen_hashes.add(digest)
        accepted.append(doc)

    return accepted, excluded


def detect_near_duplicates(documents):

    print("\nChecking near-duplicates...")

    shingles = {
        doc["id"]: word_shingles(doc["text"])
        for doc in documents
    }

    matches = []

    for i, first in enumerate(documents):

        for second in documents[i + 1:]:

            score = jaccard_similarity(
                shingles[first["id"]],
                shingles[second["id"]]
            )

            if score >= 0.50:

                matches.append({
                    "first": first["id"],
                    "second": second["id"],
                    "similarity": round(score, 4)
                })

    return matches


def create_groups(documents, near_duplicates):

    parents = {
        doc["id"]: doc["id"]
        for doc in documents
    }

    def find(item):

        while parents[item] != item:

            parents[item] = parents[parents[item]]
            item = parents[item]

        return item

    def union(a, b):

        parents[find(b)] = find(a)

    work_groups = defaultdict(list)

    for doc in documents:

        work_groups[doc["work_id"]].append(
            doc["id"]
        )

    # Keep related volumes and translations together.
    for members in work_groups.values():

        for member in members[1:]:

            union(members[0], member)

    # Keep potential near-duplicates together.
    for match in near_duplicates:

        union(
            match["first"],
            match["second"]
        )

    groups = defaultdict(list)

    for doc in documents:

        groups[find(doc["id"])].append(doc)

    return list(groups.values())


def split_documents(groups):

    if len(groups) < 3:
        raise ValueError(
            "Not enough independent document groups"
        )

    rng = random.Random(SEED)

    rng.shuffle(groups)

    def group_words(group):

        return sum(
            len(doc["text"].split())
            for doc in group
        )

    groups.sort(
        key=group_words,
        reverse=True
    )

    total_words = sum(
        group_words(group)
        for group in groups
    )

    targets = {
        name: total_words * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    splits = {
        name: []
        for name in SPLIT_RATIOS
    }

    counts = {
        name: 0
        for name in SPLIT_RATIOS
    }

    for group in groups:

        size = group_words(group)

        destination = max(
            targets,
            key=lambda name: (
                targets[name] - counts[name]
            )
        )

        splits[destination].extend(group)
        counts[destination] += size

    # Ensure validation and test are nonempty.
    for name in ("val", "test"):

        if not splits[name]:
            raise ValueError(
                f"Empty {name} split"
            )

    return splits


def validate_splits(splits):

    seen_ids = set()
    seen_hashes = set()
    work_assignments = {}

    for split, documents in splits.items():

        for doc in documents:

            document_id = doc["id"]
            work_id = doc["work_id"]
            digest = sha256(doc["text"])

            if document_id in seen_ids:
                raise ValueError("Document leakage")

            if digest in seen_hashes:
                raise ValueError("Exact text leakage")

            if (
                work_id in work_assignments
                and work_assignments[work_id] != split
            ):
                raise ValueError("Related work leakage")

            seen_ids.add(document_id)
            seen_hashes.add(digest)

            work_assignments[work_id] = split


def export_splits(splits):

    statistics = {}

    for name, documents in splits.items():

        text = "\n\n".join(
            doc["text"]
            for doc in documents
        )

        text_path = PROCESSED / f"{name}.txt"

        text_path.write_bytes(
            text.encode("utf-8")
        )

        jsonl_path = PROCESSED / f"{name}.jsonl"

        with jsonl_path.open(
            "w", encoding="utf-8"
        ) as file:

            for doc in documents:

                file.write(
                    json.dumps(
                        doc,
                        ensure_ascii=False
                    ) + "\n"
                )

        categories = Counter()

        for doc in documents:

            categories[doc["category"]] += len(
                doc["text"].split()
            )

        statistics[name] = {
            "documents": len(documents),
            "words": len(text.split()),
            "characters": len(text),
            "sha256": sha256(text),
            "categories": dict(categories),
            "document_ids": [
                doc["id"]
                for doc in documents
            ]
        }

    return statistics


def main():

    print("=" * 70)
    print("SOPHOS - FINAL CORPUS V2 PIPELINE")
    print("=" * 70)

    documents = load_corpus()

    accepted, excluded = filter_documents(
        documents
    )

    print(f"Original documents: {len(documents)}")
    print(f"Accepted documents: {len(accepted)}")
    print(f"Excluded documents: {len(excluded)}")

    for item in excluded:

        print(
            f"  {item['id']}: {item['reason']}"
        )

    near_duplicates = detect_near_duplicates(
        accepted
    )

    print(
        "Potential near-duplicate pairs:",
        len(near_duplicates)
    )

    for match in near_duplicates:
        print(match)

    groups = create_groups(
        accepted,
        near_duplicates
    )

    splits = split_documents(groups)

    validate_splits(splits)

    statistics = export_splits(splits)

    total_words = sum(
        item["words"]
        for item in statistics.values()
    )

    report = {
        "dataset_version": "0.2.0",
        "seed": SEED,
        "source_policy": "provisional_US_public_domain",
        "original_documents": len(documents),
        "accepted_documents": len(accepted),
        "excluded_documents": excluded,
        "near_duplicate_pairs": near_duplicates,
        "independent_groups": len(groups),
        "total_words": total_words,
        "splits": statistics
    }

    report_path = (
        METADATA / "final_corpus_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL DATASET STATISTICS")
    print("=" * 70)

    for name, stats in statistics.items():

        percentage = (
            100 * stats["words"] / total_words
        )

        print(f"\n{name.upper()}")

        print(
            f"Documents: {stats['documents']}"
        )

        print(
            f"Words: {stats['words']:,}"
        )

        print(
            f"Percentage: {percentage:.2f}%"
        )

        print(
            f"Characters: {stats['characters']:,}"
        )

        print(
            f"Categories: {stats['categories']}"
        )

    print(f"\nTotal words: {total_words:,}")

    print(f"Report: {report_path}")

    print("\nCORPUS FINALIZATION COMPLETED")


if __name__ == "__main__":
    main()
