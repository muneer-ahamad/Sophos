
import sys
import json
import time
import argparse
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.inference.loader import load_gpt
from src.evaluation.metrics import evaluate_language_model
from src.training.checkpoint import file_sha256


EXPERIMENT_DIR = (
    ROOT_DIR /
    "experiments/gpt/sophos-gpt-character-v1"
)

DATA_DIR = ROOT_DIR / "data/tokenized"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--include-test",
        action="store_true"
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=64
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    model, tokenizer, checkpoint = load_gpt()

    splits = ["train", "val"]

    if args.include_test:

        splits.append("test")

    report = {
        "model": "Sophos-GPT",
        "parameters": model.count_parameters(),
        "checkpoint_iteration": checkpoint["iteration"],
        "block_size": model.block_size,
        "stride": args.stride,
        "splits": {}
    }

    print("=" * 60)
    print("SOPHOS - FULL GPT EVALUATION")
    print("=" * 60)

    print(f"Parameters: {model.count_parameters():,}")
    print(f"Checkpoint iteration: {checkpoint['iteration']}")
    print(f"Context length: {model.block_size}")
    print(f"Evaluation stride: {args.stride}")

    for split in splits:

        filepath = DATA_DIR / f"{split}.pt"

        if split in checkpoint["fingerprints"]:

            if (
                file_sha256(filepath)
                != checkpoint["fingerprints"][split]
            ):

                raise ValueError(
                    f"{split} dataset fingerprint mismatch"
                )

        tokens = torch.load(
            filepath,
            map_location="cpu",
            weights_only=True
        )

        start = time.perf_counter()

        print(f"\nEvaluating {split.upper()}...", flush=True)

        metrics = evaluate_language_model(
            model=model,
            tokens=tokens,
            block_size=model.block_size,
            stride=args.stride,
            batch_size=16,
            device="cpu",
            unk_id=tokenizer.unk_id
        )

        metrics["elapsed_seconds"] = (
            time.perf_counter() - start
        )

        report["splits"][split] = metrics

        print("-" * 40)

        print(
            f"Evaluated tokens: "
            f"{metrics['evaluated_tokens']:,}"
        )

        print(
            f"Cross-entropy: "
            f"{metrics['cross_entropy']:.6f}"
        )

        print(
            f"Perplexity: "
            f"{metrics['perplexity']:.4f}"
        )

        print(
            f"Bits per token: "
            f"{metrics['bits_per_token']:.4f}"
        )

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Unknown tokens: "
            f"{metrics['unknown_tokens']:,}"
        )

        print(
            f"Evaluation time: "
            f"{metrics['elapsed_seconds']:.2f}s"
        )

    output_path = (
        EXPERIMENT_DIR / "evaluation_report.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    baseline_path = (
        ROOT_DIR /
        "experiments/bigram/evaluation_report.json"
    )

    if baseline_path.exists():

        baseline = json.loads(
            baseline_path.read_text(encoding="utf-8")
        )

        print("\nBIGRAM COMPARISON")
        print("-" * 60)

        # Handle the common report structures.
        baseline_splits = baseline.get(
            "splits", baseline
        )

        for split in splits:

            old = baseline_splits.get(split)

            if not isinstance(old, dict):
                continue

            old_loss = old.get(
                "cross_entropy", old.get("loss")
            )

            if old_loss is None:
                continue

            new_loss = report["splits"][split]["cross_entropy"]

            improvement = (
                1 - new_loss / old_loss
            ) * 100

            print(
                f"{split.upper()}: "
                f"{old_loss:.4f} -> {new_loss:.4f} "
                f"({improvement:.2f}% reduction)"
            )

    print("\nEVALUATION COMPLETED")
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
