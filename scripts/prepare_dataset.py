
import sys
import json
import hashlib
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TOKENIZED_DIR = ROOT_DIR / "data" / "tokenized"

TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)

TOKENIZED_DIR.mkdir(parents=True, exist_ok=True)


def prepare_split(split, tokenizer):

    text_path = PROCESSED_DIR / f"{split}.txt"

    text = text_path.read_text(encoding="utf-8")

    token_ids = tokenizer.encode(text)

    tensor = torch.tensor(
        token_ids,
        dtype=torch.long
    )

    # Validate the tensor.
    assert tensor.ndim == 1
    assert tensor.numel() > 0
    assert tensor.min().item() >= 0

    assert (
        tensor.max().item()
        < tokenizer.vocab_size
    )

    output_path = TOKENIZED_DIR / f"{split}.pt"

    torch.save(tensor, output_path)

    unknown_count = (
        tensor == tokenizer.unk_id
    ).sum().item()

    memory_mb = (
        tensor.numel()
        * tensor.element_size()
        / (1024 ** 2)
    )

    print(f"\n{split.upper()} SET")
    print("-" * 40)
    print(f"Shape: {tensor.shape}")
    print(f"Data type: {tensor.dtype}")
    print(f"Tokens: {tensor.numel():,}")
    print(f"Minimum ID: {tensor.min().item()}")
    print(f"Maximum ID: {tensor.max().item()}")
    print(f"Unknown tokens: {unknown_count:,}")
    print(f"Tensor memory: {memory_mb:.2f} MiB")
    print(f"Saved: {output_path.name}")

    return {
        "tokens": tensor.numel(),
        "dtype": str(tensor.dtype),
        "unknown_tokens": unknown_count,
        "memory_mib": memory_mb,
        "filename": output_path.name,
        "source_sha256": hashlib.sha256(
            text_path.read_bytes()
        ).hexdigest()
    }


def main():

    print("=" * 60)
    print("SOPHOS - DATASET TENSOR PREPARATION")
    print("=" * 60)

    tokenizer = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    metadata = {
        "dataset_version": "0.1.0",
        "tokenizer_type": "character",
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": hashlib.sha256(
            TOKENIZER_PATH.read_bytes()
        ).hexdigest(),
        "splits": {}
    }

    for split in ["train", "val", "test"]:

        metadata["splits"][split] = prepare_split(
            split,
            tokenizer
        )

    metadata_path = TOKENIZED_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Metadata saved: {metadata_path}")


if __name__ == "__main__":
    main()
