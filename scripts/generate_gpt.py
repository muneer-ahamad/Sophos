
import sys
import argparse
import time
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.inference.loader import load_gpt


def main():

    parser = argparse.ArgumentParser(
        description="Sophos GPT Text Generation"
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
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=30
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    torch.manual_seed(args.seed)

    model, tokenizer, checkpoint = load_gpt()

    prompt_ids = tokenizer.encode(args.prompt)

    if not prompt_ids:

        raise ValueError("Prompt cannot be empty")

    if tokenizer.unk_id in prompt_ids:

        print(
            "[WARNING] Prompt contains unknown characters"
        )

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long
    )

    blocked_ids = [
        tokenizer.pad_id,
        tokenizer.unk_id,
        tokenizer.bos_id,
        tokenizer.eos_id
    ]

    start = time.perf_counter()

    generated = model.generate(
        idx=context,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        blocked_token_ids=blocked_ids
    )

    elapsed = time.perf_counter() - start

    text = tokenizer.decode(
        generated[0].tolist()
    )

    print("=" * 60)
    print("SOPHOS GPT - TEXT GENERATION")
    print("=" * 60)

    print(f"Checkpoint: {checkpoint['iteration']}")
    print(f"Prompt: {args.prompt}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-k: {args.top_k}")
    print(f"Generated tokens: {args.tokens}")

    print("\nGENERATED TEXT")
    print("-" * 60)
    print(text)
    print("-" * 60)

    print(f"Generation time: {elapsed:.2f}s")

    if elapsed > 0:

        print(
            f"Generation speed: "
            f"{args.tokens / elapsed:.2f} tokens/sec"
        )


if __name__ == "__main__":
    main()
