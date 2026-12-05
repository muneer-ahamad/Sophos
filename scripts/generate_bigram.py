
import sys
import argparse
import hashlib
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.bigram import BigramLanguageModel

from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)

CHECKPOINT_PATH = (
    ROOT_DIR
    / "checkpoints"
    / "bigram"
    / "best.pt"
)


def load_model():

    tokenizer = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    current_hash = hashlib.sha256(
        TOKENIZER_PATH.read_bytes()
    ).hexdigest()

    if current_hash != checkpoint["tokenizer_sha256"]:

        raise ValueError(
            "Tokenizer does not match checkpoint"
        )

    if tokenizer.vocab_size != checkpoint["vocab_size"]:

        raise ValueError(
            "Vocabulary size mismatch"
        )

    model = BigramLanguageModel(
        vocab_size=checkpoint["vocab_size"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, tokenizer, checkpoint


def main():

    parser = argparse.ArgumentParser(
        description="Sophos Bigram Text Generation"
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Zeus"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=300
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if not args.prompt:
        parser.error("Prompt cannot be empty")

    if args.tokens < 0:
        parser.error("Token count cannot be negative")

    if args.temperature <= 0:
        parser.error("Temperature must be positive")

    torch.manual_seed(args.seed)

    model, tokenizer, checkpoint = load_model()

    token_ids = tokenizer.encode(args.prompt)

    if tokenizer.unk_id in token_ids:

        print(
            "[WARNING] Prompt contains unknown characters."
        )

    context = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    generated = model.generate(
        context,
        max_new_tokens=args.tokens,
        temperature=args.temperature
    )

    text = tokenizer.decode(
        generated[0].tolist()
    )

    print("=" * 60)
    print("SOPHOS - BIGRAM INFERENCE")
    print("=" * 60)

    print(f"Checkpoint: {checkpoint['iteration']}")
    print(f"Prompt: {args.prompt}")
    print(f"New tokens: {args.tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Seed: {args.seed}")

    print("\nGENERATED TEXT")
    print("-" * 60)

    print(text)


if __name__ == "__main__":
    main()
