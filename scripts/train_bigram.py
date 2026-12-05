
import sys
import json
import math
import time
import hashlib
from pathlib import Path

import torch
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.bigram import BigramLanguageModel
from src.data.dataset import LanguageModelDataset
from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


CONFIG_PATH = ROOT_DIR / "configs" / "bigram.json"

DATA_DIR = ROOT_DIR / "data" / "tokenized"

TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)

CHECKPOINT_DIR = (
    ROOT_DIR / "checkpoints" / "bigram"
)

EXPERIMENT_DIR = (
    ROOT_DIR / "experiments" / "bigram"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPERIMENT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


@torch.no_grad()
def estimate_loss(model, datasets, config):

    results = {}

    was_training = model.training

    model.eval()

    for split, dataset in datasets.items():

        # Fixed evaluation samples make loss
        # comparisons more consistent.

        generator = torch.Generator().manual_seed(
            config["seed"] + 100
        )

        losses = []

        for _ in range(config["eval_iters"]):

            x, y = dataset.get_batch(
                batch_size=config["batch_size"],
                device=config["device"],
                generator=generator
            )

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train(was_training)

    return results


def save_checkpoint(
    model,
    optimizer,
    config,
    iteration,
    losses,
    filepath
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab_size": model.vocab_size,
        "config": config,
        "iteration": iteration,
        "losses": losses,
        "tokenizer_sha256": hashlib.sha256(
            TOKENIZER_PATH.read_bytes()
        ).hexdigest()
    }

    torch.save(checkpoint, filepath)


def plot_losses(history):

    iterations = [
        item["iteration"] for item in history
    ]

    train_losses = [
        item["train_loss"] for item in history
    ]

    val_losses = [
        item["val_loss"] for item in history
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        iterations,
        train_losses,
        label="Training loss",
        marker="o"
    )

    plt.plot(
        iterations,
        val_losses,
        label="Validation loss",
        marker="o"
    )

    plt.xlabel("Training iteration")
    plt.ylabel("Cross-entropy loss")
    plt.title("Sophos Bigram - Learning Curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        EXPERIMENT_DIR / "loss_curve.png",
        dpi=150
    )

    plt.close()


def main():

    config = json.loads(
        CONFIG_PATH.read_text(encoding="utf-8")
    )

    torch.manual_seed(config["seed"])

    torch.set_num_threads(
        config["num_threads"]
    )

    device = config["device"]

    tokenizer = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    datasets = {
        split: LanguageModelDataset.from_file(
            DATA_DIR / f"{split}.pt",
            block_size=config["block_size"]
        )
        for split in ["train", "val"]
    }

    model = BigramLanguageModel(
        vocab_size=tokenizer.vocab_size
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("SOPHOS - BIGRAM LANGUAGE MODEL TRAINING")
    print("=" * 60)

    print(f"Device: {device}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Trainable parameters: {parameter_count:,}")
    print(f"Training iterations: {config['max_iters']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Block size: {config['block_size']}")

    print(
        f"Uniform prediction loss: "
        f"{math.log(tokenizer.vocab_size):.4f}"
    )

    history = []
    best_val_loss = float("inf")

    start_time = time.perf_counter()

    train_generator = torch.Generator().manual_seed(
        config["seed"]
    )

    model.train()

    for iteration in range(config["max_iters"] + 1):

        should_evaluate = (
            iteration % config["eval_interval"] == 0
            or iteration == config["max_iters"]
        )

        if should_evaluate:

            losses = estimate_loss(
                model,
                datasets,
                config
            )

            record = {
                "iteration": iteration,
                "train_loss": losses["train"],
                "val_loss": losses["val"],
                "train_perplexity": math.exp(
                    losses["train"]
                ),
                "val_perplexity": math.exp(
                    losses["val"]
                )
            }

            history.append(record)

            print(
                f"Step {iteration:5d} | "
                f"Train loss: {losses['train']:.4f} | "
                f"Val loss: {losses['val']:.4f} | "
                f"Val PPL: {record['val_perplexity']:.2f}"
            )

            if losses["val"] < best_val_loss:

                best_val_loss = losses["val"]

                save_checkpoint(
                    model,
                    optimizer,
                    config,
                    iteration,
                    losses,
                    CHECKPOINT_DIR / "best.pt"
                )

        if iteration == config["max_iters"]:
            break

        # 1. Sample a training batch.

        x, y = datasets["train"].get_batch(
            batch_size=config["batch_size"],
            device=device,
            generator=train_generator
        )

        # 2. Forward pass.

        logits, loss = model(x, y)

        # 3. Clear old gradients.

        optimizer.zero_grad(set_to_none=True)

        # 4. Backpropagation.

        loss.backward()

        # 5. Update model parameters.

        optimizer.step()

    elapsed = time.perf_counter() - start_time

    save_checkpoint(
        model,
        optimizer,
        config,
        config["max_iters"],
        losses,
        CHECKPOINT_DIR / "final.pt"
    )

    plot_losses(history)

    report = {
        "model_name": config["model_name"],
        "parameters": parameter_count,
        "training_seconds": elapsed,
        "best_val_loss": best_val_loss,
        "history": history
    }

    report_path = (
        EXPERIMENT_DIR / "training_history.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    # Generate using the best validation checkpoint.

    checkpoint = torch.load(
        CHECKPOINT_DIR / "best.pt",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    prompt = "Zeus"

    context = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=config["generation_tokens"],
        temperature=config["temperature"]
    )

    generated_text = tokenizer.decode(
        generated[0].tolist()
    )

    (
        EXPERIMENT_DIR / "generated_sample.txt"
    ).write_text(
        generated_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Best validation loss: {best_val_loss:.4f}")

    print(
        f"Best checkpoint iteration: "
        f"{checkpoint['iteration']}"
    )

    print("\nGENERATED TEXT")
    print("-" * 60)
    print(generated_text)

    print("\nCheckpoints saved:", CHECKPOINT_DIR)
    print("Experiment results:", EXPERIMENT_DIR)


if __name__ == "__main__":
    main()
