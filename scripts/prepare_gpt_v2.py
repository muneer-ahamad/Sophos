
import sys
import json
import time
import hashlib

from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer


PROCESSED = ROOT / "data/v2/processed"

TOKENIZED = ROOT / "data/v2/tokenized"

ARTIFACTS = ROOT / "artifacts/tokenizers/v2"

EXPERIMENTS = ROOT / "experiments/tokenizer/v2"

MODEL_CONFIG = ROOT / "configs/gpt_v2.json"

VOCAB_SIZES = [2048, 4096, 8192]


def file_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_documents(split):

    path = PROCESSED / f"{split}.jsonl"

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def benchmark(tokenizer, text):

    start = time.perf_counter()

    tokens = tokenizer.encode(text)

    encoding_seconds = (
        time.perf_counter() - start
    )

    start = time.perf_counter()

    decoded = tokenizer.decode(
        tokens,
        errors="strict"
    )

    decoding_seconds = (
        time.perf_counter() - start
    )

    if decoded != text:

        raise ValueError(
            "Tokenizer round-trip failed"
        )

    if tokenizer.unk_id in tokens:

        raise ValueError(
            "Unexpected unknown token"
        )

    return {
        "characters": len(text),
        "bytes": len(text.encode("utf-8")),
        "tokens": len(tokens),
        "characters_per_token": (
            len(text) / len(tokens)
        ),
        "bytes_per_token": (
            len(text.encode("utf-8"))
            / len(tokens)
        ),
        "encoding_seconds": encoding_seconds,
        "decoding_seconds": decoding_seconds,
        "lossless": True
    }


def train_tokenizers(train_text, val_text):

    results = []

    for size in VOCAB_SIZES:

        print("\n" + "=" * 70)
        print(f"TRAINING BPE - VOCABULARY {size}")
        print("=" * 70)

        tokenizer = BPETokenizer()

        start = time.perf_counter()

        tokenizer.train(
            train_text,
            vocab_size=size,
            min_frequency=2,
            verbose=False
        )

        training_seconds = (
            time.perf_counter() - start
        )

        path = (
            ARTIFACTS / f"bpe_{size}.json"
        )

        tokenizer.save(path)

        tokenizer = BPETokenizer.load(path)

        result = {
            "requested_vocab_size": size,
            "actual_vocab_size": (
                tokenizer.vocab_size
            ),
            "training_seconds": training_seconds,
            "tokenizer_sha256": file_sha256(path),
            "train": benchmark(
                tokenizer, train_text
            ),
            "val": benchmark(
                tokenizer, val_text
            )
        }

        results.append(result)

        print(
            "Vocabulary:",
            tokenizer.vocab_size
        )

        print(
            f"Training time: "
            f"{training_seconds:.2f}s"
        )

        for split in ("train", "val"):

            stats = result[split]

            print(
                f"{split.upper()}: "
                f"{stats['tokens']:,} tokens | "
                f"{stats['bytes_per_token']:.3f} "
                "bytes/token"
            )

    return results


def tokenize_documents(tokenizer, documents):

    tensors = []

    for doc in documents:

        ids = tokenizer.encode(
            doc["text"],
            add_bos=True,
            add_eos=True
        )

        if tokenizer.unk_id in ids:

            raise ValueError(
                f"Unknown token in {doc['id']}"
            )

        if tokenizer.decode(
            ids, errors="strict"
        ) != doc["text"]:

            raise ValueError(
                f"Round-trip failed: {doc['id']}"
            )

        tensors.append(
            torch.tensor(
                ids,
                dtype=torch.long
            )
        )

    return torch.cat(tensors)


def main():

    for directory in (
        TOKENIZED,
        ARTIFACTS,
        EXPERIMENTS
    ):

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    config = json.loads(
        MODEL_CONFIG.read_text(
            encoding="utf-8"
        )
    )

    selected_size = config["vocab_size"]

    if selected_size not in VOCAB_SIZES:

        raise ValueError(
            "Selected vocabulary not in candidates"
        )

    train_docs = read_documents("train")

    val_docs = read_documents("val")

    train_text = "\n\n".join(
        doc["text"] for doc in train_docs
    )

    val_text = "\n\n".join(
        doc["text"] for doc in val_docs
    )

    results = train_tokenizers(
        train_text,
        val_text
    )

    report = {
        "dataset_version": "0.2.0",
        "train_sha256": file_sha256(
            PROCESSED / "train.jsonl"
        ),
        "val_sha256": file_sha256(
            PROCESSED / "val.jsonl"
        ),
        "candidates": results
    }

    (
        EXPERIMENTS / "benchmark.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    tokenizer_path = (
        ARTIFACTS / f"bpe_{selected_size}.json"
    )

    tokenizer = BPETokenizer.load(
        tokenizer_path
    )

    if tokenizer.vocab_size != selected_size:

        raise ValueError(
            "Actual vocabulary differs from model config"
        )

    metadata = {
        "dataset_version": "0.2.0",
        "tokenizer_type": "byte_level_bpe",
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_path": str(
            tokenizer_path.relative_to(ROOT)
        ),
        "tokenizer_sha256": file_sha256(
            tokenizer_path
        ),
        "document_boundaries": "bos_eos",
        "splits": {}
    }

    print("\n" + "=" * 70)
    print("PREPARING TOKENIZED DATASET")
    print("=" * 70)

    for split in ("train", "val", "test"):

        documents = read_documents(split)

        tokens = tokenize_documents(
            tokenizer,
            documents
        )

        if tokens.ndim != 1:

            raise ValueError(
                "Expected 1D token tensor"
            )

        if tokens.min().item() < 0:

            raise ValueError(
                "Negative token ID"
            )

        if tokens.max().item() >= selected_size:

            raise ValueError(
                "Token outside vocabulary"
            )

        if len(tokens) <= config["block_size"]:

            raise ValueError(
                f"Insufficient tokens: {split}"
            )

        path = TOKENIZED / f"{split}.pt"

        torch.save(tokens, path)

        memory_mib = (
            tokens.numel()
            * tokens.element_size()
            / 1024 ** 2
        )

        metadata["splits"][split] = {
            "documents": len(documents),
            "tokens": tokens.numel(),
            "dtype": str(tokens.dtype),
            "memory_mib": memory_mib,
            "unknown_tokens": int(
                (tokens == tokenizer.unk_id)
                .sum().item()
            ),
            "filename": path.name,
            "source_sha256": file_sha256(
                PROCESSED / f"{split}.jsonl"
            ),
            "tensor_sha256": file_sha256(path)
        }

        print(
            f"{split.upper():<8} "
            f"{tokens.numel():>12,} tokens | "
            f"{memory_mib:.2f} MiB"
        )

    (
        TOKENIZED / "metadata.json"
    ).write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nTOKENIZER COMPARISON")

    for result in results:

        print(
            f"Vocab: {result['actual_vocab_size']} | "
            f"Train bytes/token: "
            f"{result['train']['bytes_per_token']:.3f} | "
            f"Val bytes/token: "
            f"{result['val']['bytes_per_token']:.3f}"
        )

    print(
        f"\nSelected vocabulary: {selected_size}"
    )

    print("GPT V2 DATA PREPARATION COMPLETED")


if __name__ == "__main__":

    main()
