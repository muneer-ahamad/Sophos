
import sys
import json
import random
import hashlib

from pathlib import Path
from collections import defaultdict, Counter

import spacy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instruction.passages import extract_passages
from src.instruction.generator import generate_examples
from src.instruction.behavior import generate_behavior_examples
from src.instruction.formatting import encode_conversation
from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer


def write_jsonl(path, records):

    with path.open("w", encoding="utf-8") as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def main():

    config = json.loads(
        (ROOT / "configs/instruction_dataset.json")
        .read_text(encoding="utf-8")
    )

    rng = random.Random(config["seed"])

    output = ROOT / config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.load(
        ROOT / config["tokenizer_path"]
    )

    nlp = spacy.load(
        "en_core_web_sm",
        disable=["lemmatizer", "tagger", "attribute_ruler"]
    )

    with (ROOT / config["source_path"]).open(
        encoding="utf-8"
    ) as file:

        documents = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    passages_by_category = defaultdict(list)

    print("EXTRACTING PASSAGES")
    print("=" * 60)

    for document in documents:

        passages = list(
            extract_passages(
                document,
                nlp,
                min_words=config["min_passage_words"],
                max_words=config["max_passage_words"]
            )
        )

        passages_by_category[
            document["category"]
        ].extend(passages)

        print(
            document["id"],
            "| passages:",
            len(passages)
        )

    seen = set()
    rejected = Counter()
    examples = []

    def accept(example):

        signature = json.dumps(
            {
                "context": example["context"],
                "messages": example["messages"]
            },
            sort_keys=True,
            ensure_ascii=False
        )

        fingerprint = hashlib.sha256(
            signature.encode("utf-8")
        ).hexdigest()

        if fingerprint in seen:

            rejected["duplicate"] += 1
            return False

        try:

            encoded = encode_conversation(
                tokenizer,
                example["messages"],
                context=example["context"],
                max_length=config[
                    "max_sequence_length"
                ]
            )

        except ValueError:

            rejected["invalid_or_too_long"] += 1
            return False

        example["token_count"] = len(
            encoded["input_ids"]
        )

        example["supervised_tokens"] = sum(
            label != -100
            for label in encoded["labels"]
        )

        seen.add(fingerprint)
        return True

    print("\nGENERATING INSTRUCTIONS")
    print("=" * 60)

    for category, target in config[
        "category_targets"
    ].items():

        passages = passages_by_category[category]
        rng.shuffle(passages)

        count = 0

        for passage in passages:

            candidates = list(
                generate_examples(
                    passage, nlp, rng
                )
            )

            rng.shuffle(candidates)

            for example in candidates:

                if count >= target:
                    break

                if accept(example):

                    examples.append(example)
                    count += 1

            if count >= target:
                break

        print(
            f"{category}: {count}/{target}"
        )

    for example in generate_behavior_examples():

        if accept(example):
            examples.append(example)

    # Group related examples before splitting.
    # All examples from one source paragraph stay
    # together, including different passage windows.

    groups = defaultdict(list)

    for example in examples:

        if example["source_passage_id"]:

            key = (
                example["source_document_ids"][0]
                + ":"
                + str(
                    example["source_paragraph_index"]
                )
            )

        else:

            key = (
                "behavior:"
                + example["messages"][0]["content"]
                .strip().lower()
            )

        groups[key].append(example)

    # Approximately stratified grouped split.

    category_groups = defaultdict(list)

    for group in groups.values():

        category_groups[
            group[0]["category"]
        ].append(group)

    train = []
    val = []

    for category, group_list in category_groups.items():

        rng.shuffle(group_list)

        total = sum(
            len(group)
            for group in group_list
        )

        target = round(
            total * config["validation_ratio"]
        )

        val_count = 0

        for index, group in enumerate(group_list):

            if (
                val_count < target
                and index < len(group_list) - 1
            ):

                val.extend(group)
                val_count += len(group)

            else:

                train.extend(group)

    rng.shuffle(train)
    rng.shuffle(val)

    assert train and val

    assert not (
        {item["id"] for item in train}
        & {item["id"] for item in val}
    )

    train_passages = {
        item["source_passage_id"]
        for item in train
        if item["source_passage_id"]
    }

    val_passages = {
        item["source_passage_id"]
        for item in val
        if item["source_passage_id"]
    }

    assert not train_passages & val_passages

    write_jsonl(output / "train.jsonl", train)
    write_jsonl(output / "val.jsonl", val)

    report = {
        "dataset_version": config["dataset_version"],
        "source_documents": len(documents),
        "extracted_passages": {
            category: len(passages)
            for category, passages
            in passages_by_category.items()
        },
        "total_examples": len(examples),
        "train_examples": len(train),
        "val_examples": len(val),
        "categories": dict(
            Counter(
                item["category"]
                for item in examples
            )
        ),
        "task_types": dict(
            Counter(
                item["task_type"]
                for item in examples
            )
        ),
        "generation_methods": dict(
            Counter(
                item["generation_method"]
                for item in examples
            )
        ),
        "average_tokens": round(
            sum(
                item["token_count"]
                for item in examples
            ) / len(examples),
            2
        ),
        "max_tokens": max(
            item["token_count"]
            for item in examples
        ),
        "supervised_token_ratio": round(
            sum(
                item["supervised_tokens"]
                for item in examples
            )
            / sum(
                item["token_count"]
                for item in examples
            ),
            4
        ),
        "rejected": dict(rejected)
    }

    metadata = ROOT / "data/instruction/metadata"
    metadata.mkdir(parents=True, exist_ok=True)

    (metadata / "dataset_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    samples = []

    for task in report["task_types"]:

        candidates = [
            item for item in train
            if item["task_type"] == task
        ]

        if candidates:

            samples.extend(
                rng.sample(
                    candidates,
                    min(3, len(candidates))
                )
            )

    (metadata / "samples.json").write_text(
        json.dumps(
            samples,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\nINSTRUCTION DATASET REPORT")
    print("=" * 60)
    print(json.dumps(report, indent=4))

    print("\nDATASET BUILD SUCCESSFUL")


if __name__ == "__main__":
    main()
