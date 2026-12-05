
import sys
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import LanguageModelDataset

from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


TOKENIZED_DIR = ROOT_DIR / "data" / "tokenized"

TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)


def main():

    torch.manual_seed(42)

    batch_size = 4
    block_size = 32

    tokenizer = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    dataset = LanguageModelDataset.from_file(
        TOKENIZED_DIR / "train.pt",
        block_size=block_size
    )

    print("=" * 60)
    print("SOPHOS - TRAINING BATCH INSPECTION")
    print("=" * 60)

    print(f"Total tokens: {len(dataset.tokens):,}")
    print(f"Block size: {block_size}")
    print(f"Batch size: {batch_size}")

    print(
        f"Possible training windows: "
        f"{len(dataset):,}"
    )

    x, y = dataset.get_batch(batch_size)

    print("\nTENSOR INFORMATION")
    print("-" * 40)

    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Input dtype: {x.dtype}")
    print(f"Target dtype: {y.dtype}")

    print("\nINPUT TENSOR")
    print(x)

    print("\nTARGET TENSOR")
    print(y)

    print("\nDECODED TRAINING EXAMPLES")
    print("-" * 40)

    for i in range(batch_size):

        input_text = tokenizer.decode(
            x[i].tolist()
        )

        target_text = tokenizer.decode(
            y[i].tolist()
        )

        print(f"\nSample {i + 1}")
        print(f"Input:  {repr(input_text)}")
        print(f"Target: {repr(target_text)}")

    assert x.shape == (
        batch_size,
        block_size
    )

    assert y.shape == x.shape

    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )

    print("\n[OK] Batch dimensions are correct")
    print("[OK] Input-target alignment verified")

    print("\nNEXT-TOKEN PREDICTION EXAMPLES")
    print("-" * 40)

    for t in range(min(10, block_size)):

        context = tokenizer.decode(
            x[0, :t + 1].tolist()
        )

        target = tokenizer.decode(
            [y[0, t].item()]
        )

        print(
            f"Context: {repr(context):20} "
            f"-> Target: {repr(target)}"
        )

    print("\nBATCH INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
