
import sys
import json
import time
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset
from src.tokenizer.character_tokenizer import CharacterTokenizer
from src.training.utils import set_seed, configure_optimizer


def main():

    set_seed(42)
    torch.set_num_threads(4)

    output_dir = ROOT_DIR / "experiments/sanity_checks"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = CharacterTokenizer.load(
        ROOT_DIR /
        "artifacts/tokenizers/character_tokenizer.json"
    )

    model = SophosGPT(
        vocab_size=tokenizer.vocab_size,
        block_size=128,
        n_embd=64,
        n_head=4,
        n_layer=4,
        dropout=0.0
    )

    dataset = LanguageModelDataset.from_file(
        ROOT_DIR / "data/tokenized/train.pt",
        block_size=128
    )

    generator = torch.Generator().manual_seed(42)

    # Sample only once.
    x, y = dataset.get_batch(
        batch_size=1,
        device="cpu",
        generator=generator
    )

    optimizer = configure_optimizer(
        model,
        learning_rate=0.003,
        weight_decay=0.0
    )

    max_iters = 500
    history = []

    print("=" * 60)
    print("SOPHOS - TINY BATCH OVERFITTING")
    print("=" * 60)

    print(f"Parameters: {model.count_parameters():,}")
    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")

    print("\nFIXED TRAINING TEXT")
    print("-" * 40)
    print(tokenizer.decode(x[0].tolist()))

    start = time.perf_counter()

    model.train()

    for iteration in range(max_iters + 1):

        logits, loss = model(x, y)

        accuracy = (
            logits.argmax(dim=-1) == y
        ).float().mean().item()

        history.append({
            "iteration": iteration,
            "loss": loss.item(),
            "accuracy": accuracy
        })

        if iteration % 50 == 0:

            print(
                f"Step {iteration:4d} | "
                f"Loss: {loss.item():.6f} | "
                f"Accuracy: {accuracy * 100:.2f}%"
            )

        if iteration == max_iters:
            break

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

    elapsed = time.perf_counter() - start

    model.eval()

    with torch.no_grad():

        logits, loss = model(x, y)

        predicted_ids = logits.argmax(dim=-1)

        final_accuracy = (
            predicted_ids == y
        ).float().mean().item()

    print("\nEXPECTED NEXT TOKENS")
    print("-" * 40)
    print(tokenizer.decode(y[0].tolist()))

    print("\nPREDICTED NEXT TOKENS")
    print("-" * 40)
    print(tokenizer.decode(predicted_ids[0].tolist()))

    report = {
        "iterations": max_iters,
        "initial_loss": history[0]["loss"],
        "final_loss": loss.item(),
        "final_accuracy": final_accuracy,
        "elapsed_seconds": elapsed,
        "passed": (
            loss.item() < 0.1
            and final_accuracy >= 0.98
        )
    }

    (output_dir / "overfit_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    (output_dir / "overfit_history.json").write_text(
        json.dumps(history, indent=4),
        encoding="utf-8"
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        [row["iteration"] for row in history],
        [row["loss"] for row in history]
    )

    plt.xlabel("Iterations")
    plt.ylabel("Cross-entropy loss")
    plt.title("Sophos GPT - Tiny Batch Overfitting")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "overfit_loss.png",
        dpi=150
    )

    plt.close()

    print("\nOVERFITTING REPORT")
    print(json.dumps(report, indent=4))

    if report["passed"]:
        print("[OK] Tiny batch overfitting successful")
    else:
        print("[WARNING] Overfitting target not reached")


if __name__ == "__main__":
    main()
