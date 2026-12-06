
import sys
import json
import time
import hashlib

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


def main():

    config = json.loads(
        (ROOT_DIR / "configs/bpe.json").read_text(
            encoding="utf-8"
        )
    )

    training_path = (
        ROOT_DIR / config["training_file"]
    )

    output_path = (
        ROOT_DIR / config["output_file"]
    )

    text = training_path.read_text(
        encoding="utf-8"
    )

    tokenizer = BPETokenizer()

    print("=" * 60)
    print("SOPHOS - BYTE LEVEL BPE TRAINING")
    print("=" * 60)

    print(f"Training characters: {len(text):,}")

    print(
        f"Training bytes: "
        f"{len(text.encode('utf-8')):,}"
    )

    print(
        f"Target vocabulary: "
        f"{config['vocab_size']:,}"
    )

    print(
        f"Base vocabulary: "
        f"{tokenizer.BASE_VOCAB_SIZE}"
    )

    start = time.perf_counter()

    tokenizer.train(
        text=text,
        vocab_size=config["vocab_size"],
        min_frequency=config["min_frequency"]
    )

    training_time = time.perf_counter() - start

    tokenizer.save(output_path)

    restored = BPETokenizer.load(output_path)

    print("\nTOKENIZER TRAINING COMPLETED")
    print("-" * 60)

    print(
        f"Actual vocabulary: "
        f"{tokenizer.vocab_size:,}"
    )

    print(
        f"Learned merges: "
        f"{len(tokenizer.merges):,}"
    )

    print(
        f"Training time: "
        f"{training_time:.2f} seconds"
    )

    examples = [
        "Zeus ruled Olympus.",
        "Achilles fought against Hector.",
        "Socrates discussed justice.",
        "I love artificial intelligence.",
        "Ἀριστοτέλης",
        "“Know thyself” — Socrates.",
        "Ancient Greece 🏛️"
    ]

    print("\nTOKENIZATION EXAMPLES")
    print("-" * 60)

    for example in examples:

        encoded = tokenizer.encode(example)

        decoded = tokenizer.decode(
            encoded,
            errors="strict"
        )

        assert decoded == example

        assert restored.encode(example) == encoded

        print(f"\nOriginal: {example}")
        print(f"Token IDs: {encoded}")

        print(
            "Token bytes:",
            [tokenizer.vocab[i] for i in encoded]
        )

        print(f"Decoded: {decoded}")
        print(f"Token count: {len(encoded)}")

    print("\n[OK] Unicode round-trip tests passed")

    print("[OK] Serialization tests passed")

    character_tokenizer = CharacterTokenizer.load(
        ROOT_DIR /
        "artifacts/tokenizers/character_tokenizer.json"
    )

    report = {
        "tokenizer": config["tokenizer_name"],
        "version": config["tokenizer_version"],
        "dataset_version": config["dataset_version"],
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges),
        "training_seconds": training_time,
        "training_sha256": hashlib.sha256(
            training_path.read_bytes()
        ).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(
            output_path.read_bytes()
        ).hexdigest(),
        "splits": {}
    }

    print("\nCORPUS TOKENIZATION COMPARISON")
    print("-" * 60)

    # Keep the test set reserved.
    for split in ["train", "val"]:

        split_text = (
            ROOT_DIR /
            f"data/processed/{split}.txt"
        ).read_text(encoding="utf-8")

        start = time.perf_counter()

        bpe_ids = tokenizer.encode(split_text)

        encoding_time = time.perf_counter() - start

        character_ids = character_tokenizer.encode(
            split_text
        )

        assert tokenizer.decode(
            bpe_ids,
            errors="strict"
        ) == split_text

        unknown_tokens = bpe_ids.count(
            tokenizer.unk_id
        )

        assert unknown_tokens == 0

        compression_ratio = (
            len(character_ids) / len(bpe_ids)
        )

        reduction = (
            1 - len(bpe_ids) / len(character_ids)
        ) * 100

        metrics = {
            "characters": len(split_text),
            "character_tokens": len(character_ids),
            "bpe_tokens": len(bpe_ids),
            "compression_ratio": compression_ratio,
            "token_reduction_percent": reduction,
            "characters_per_token": (
                len(split_text) / len(bpe_ids)
            ),
            "unknown_tokens": unknown_tokens,
            "encoding_seconds": encoding_time
        }

        report["splits"][split] = metrics

        print(f"\n{split.upper()} SET")

        print(
            f"Character tokens: "
            f"{len(character_ids):,}"
        )

        print(
            f"BPE tokens: "
            f"{len(bpe_ids):,}"
        )

        print(
            f"Compression ratio: "
            f"{compression_ratio:.4f}x"
        )

        print(
            f"Token reduction: "
            f"{reduction:.2f}%"
        )

        print(
            f"Unknown tokens: "
            f"{unknown_tokens}"
        )

        print(
            f"Encoding time: "
            f"{encoding_time:.2f}s"
        )

        print("[OK] Lossless round-trip verified")

    report_dir = (
        ROOT_DIR / "experiments/tokenizer"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        report_dir / "bpe_training_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nBPE EXPERIMENT COMPLETED")

    print(f"Tokenizer: {output_path}")

    print(f"Report: {report_path}")


if __name__ == "__main__":

    main()
