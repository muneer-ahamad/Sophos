
import json
import math
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from generate_bigram import load_model


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "tokenized"

REPORT_PATH = (
    ROOT_DIR
    / "experiments"
    / "bigram"
    / "evaluation_report.json"
)


@torch.no_grad()
def evaluate(model, tokens, chunk_size=8192):

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for start in range(
        0,
        len(tokens) - 1,
        chunk_size
    ):

        end = min(
            start + chunk_size,
            len(tokens) - 1
        )

        x = tokens[start:end].unsqueeze(0)

        y = tokens[
            start + 1:end + 1
        ]

        logits, _ = model(x)

        logits = logits.squeeze(0)

        loss = F.cross_entropy(
            logits,
            y,
            reduction="sum"
        )

        predictions = logits.argmax(
            dim=-1
        )

        correct = (
            predictions == y
        ).sum().item()

        total_loss += loss.item()
        total_correct += correct
        total_tokens += y.numel()

    mean_loss = total_loss / total_tokens

    return {
        "evaluated_tokens": total_tokens,
        "cross_entropy": mean_loss,
        "perplexity": math.exp(mean_loss),
        "bits_per_token": (
            mean_loss / math.log(2)
        ),
        "accuracy": (
            total_correct / total_tokens
        )
    }


def main():

    torch.set_num_threads(4)

    model, tokenizer, checkpoint = load_model()

    metadata = json.loads(
        (DATA_DIR / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata["tokenizer_sha256"]
        != checkpoint["tokenizer_sha256"]
    ):

        raise ValueError(
            "Dataset and checkpoint tokenizer mismatch"
        )

    report = {
        "model_name": "Sophos-Bigram",
        "checkpoint_iteration": checkpoint["iteration"],
        "vocab_size": tokenizer.vocab_size,
        "parameters": sum(
            p.numel()
            for p in model.parameters()
        ),
        "evaluation_method": (
            "Full adjacent-token evaluation"
        ),
        "uniform_baseline_loss": math.log(
            tokenizer.vocab_size
        ),
        "splits": {}
    }

    print("=" * 60)
    print("SOPHOS - BIGRAM BASELINE EVALUATION")
    print("=" * 60)

    print(
        f"Checkpoint: "
        f"{checkpoint['iteration']}"
    )

    for split in ["train", "val", "test"]:

        tokens = torch.load(
            DATA_DIR / f"{split}.pt",
            map_location="cpu",
            weights_only=True
        )

        if tokens.ndim != 1 or len(tokens) < 2:

            raise ValueError(
                f"Invalid tensor for {split}"
            )

        metrics = evaluate(model, tokens)

        metrics["unknown_tokens"] = (
            tokens == tokenizer.unk_id
        ).sum().item()

        report["splits"][split] = metrics

        print(f"\n{split.upper()} SET")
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
            f"Top-1 accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Unknown tokens: "
            f"{metrics['unknown_tokens']:,}"
        )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nEVALUATION COMPLETED")
    print(f"Report saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
