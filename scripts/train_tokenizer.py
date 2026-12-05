
import sys
from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


DATA_DIR = ROOT_DIR / "data" / "processed"

TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)


def main():

    print("=" * 60)
    print("SOPHOS - CHARACTER TOKENIZER TRAINING")
    print("=" * 60)

    train_text = (
        DATA_DIR / "train.txt"
    ).read_text(encoding="utf-8")

    tokenizer = CharacterTokenizer()

    # Train exclusively on the training split.
    tokenizer.train(train_text)

    tokenizer.save(TOKENIZER_PATH)

    print(f"Training characters: {len(train_text):,}")

    print(
        f"Unique training characters: "
        f"{len(set(train_text))}"
    )

    print(
        f"Special tokens: "
        f"{len(tokenizer.SPECIAL_TOKENS)}"
    )

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    print("\nSPECIAL TOKENS")
    print("-" * 40)

    for token in tokenizer.SPECIAL_TOKENS:

        print(f"{token}: {tokenizer.stoi[token]}")

    print("\nVOCABULARY")
    print("-" * 40)

    for token, index in tokenizer.stoi.items():

        print(f"{repr(token):12} -> {index}")

    sample = "Zeus ruled Olympus."

    encoded = tokenizer.encode(sample)

    decoded = tokenizer.decode(encoded)

    print("\nENCODING AND DECODING")
    print("-" * 40)

    print(f"Original: {sample}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")

    assert decoded == sample

    # Verify the saved tokenizer can be restored.
    restored = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    assert restored.stoi == tokenizer.stoi

    assert restored.encode(sample) == encoded

    print("\n[OK] Round-trip encoding test passed")
    print("[OK] Serialization test passed")

    print("\nSPLIT TOKENIZATION STATISTICS")
    print("-" * 40)

    for split in ["train", "val", "test"]:

        text = (
            DATA_DIR / f"{split}.txt"
        ).read_text(encoding="utf-8")

        tokens = tokenizer.encode(text)

        unknown_count = tokens.count(
            tokenizer.unk_id
        )

        unknown_rate = (
            unknown_count / len(tokens) * 100
        )

        unknown_characters = Counter(
            char for char in text
            if char not in tokenizer.stoi
        )

        print(f"\n{split.upper()}")
        print(f"Tokens: {len(tokens):,}")
        print(f"Unknown tokens: {unknown_count:,}")
        print(f"Unknown rate: {unknown_rate:.6f}%")

        if unknown_characters:

            print("Unknown character frequencies:")

            for char, count in (
                unknown_characters.most_common()
            ):

                print(f"  {repr(char)}: {count:,}")

    print("\n" + "=" * 60)
    print("TOKENIZER TRAINING COMPLETED")
    print("=" * 60)

    print(f"Saved tokenizer: {TOKENIZER_PATH}")


if __name__ == "__main__":
    main()
