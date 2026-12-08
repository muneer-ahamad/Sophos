
import sys
import json
import hashlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.instruction.knowledge import (
    generate_knowledge_examples
)

from src.instruction.formatting import (
    encode_conversation
)

from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer


SOURCE = ROOT / "data/instruction/refined"
OUTPUT = ROOT / "data/instruction/tokenized"
BASE = ROOT / "artifacts/models/sophos-v2-base"

OUTPUT.mkdir(parents=True, exist_ok=True)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_jsonl(path):

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


tokenizer = BPETokenizer.load(
    BASE / "tokenizer.json"
)

# Preserve authored knowledge examples for review.
knowledge = list(generate_knowledge_examples())

review_path = (
    ROOT / "data/instruction/raw/knowledge_review.jsonl"
)

review_path.parent.mkdir(
    parents=True, exist_ok=True
)

with review_path.open("w", encoding="utf-8") as file:

    for example in knowledge:

        file.write(
            json.dumps(
                example,
                ensure_ascii=False
            ) + "\n"
        )

report = {
    "dataset_version": "0.2.0",
    "tokenizer_sha256": sha256(
        BASE / "tokenizer.json"
    ),
    "base_model_sha256": sha256(
        BASE / "model.pt"
    ),
    "knowledge_examples_pending_review": len(knowledge),
    "splits": {}
}

for split in ["train", "val"]:

    records = read_jsonl(
        SOURCE / f"{split}.jsonl"
    )

    encoded_records = []

    for record in records:

        encoded = encode_conversation(
            tokenizer,
            record["messages"],
            context=record.get("context", ""),
            max_length=512
        )

        ids = encoded["input_ids"]
        labels = encoded["labels"]

        assert len(ids) == len(labels)
        assert len(ids) <= 512
        assert all(0 <= token < 4096 for token in ids)

        assert all(
            label == -100 or label == token
            for token, label in zip(ids, labels)
        )

        assert any(
            label != -100
            for label in labels[1:]
        )

        encoded_records.append({
            "id": record["id"],
            "input_ids": ids,
            "labels": labels
        })

    path = OUTPUT / f"{split}.pt"

    torch.save(encoded_records, path)

    total_tokens = sum(
        len(item["input_ids"]) - 1
        for item in encoded_records
    )

    supervised_tokens = sum(
        sum(label != -100 for label in item["labels"][1:])
        for item in encoded_records
    )

    report["splits"][split] = {
        "examples": len(encoded_records),
        "tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "supervised_ratio": (
            supervised_tokens / total_tokens
        ),
        "sha256": sha256(path)
    }

(OUTPUT / "metadata.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(json.dumps(report, indent=4))
print("\nINSTRUCTION TOKENIZATION COMPLETE")
