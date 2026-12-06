
import sys
import json
import math
import time
import argparse
import inspect
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset
from src.tokenizer.character_tokenizer import CharacterTokenizer

from src.training.utils import (
    set_seed,
    get_learning_rate,
    update_learning_rate,
    configure_optimizer,
    estimate_loss
)

from src.training.checkpoint import (
    file_sha256,
    save_checkpoint,
    load_checkpoint,
    capture_rng_state,
    restore_rng_state
)


CONFIG_PATH = ROOT_DIR / "configs" / "pretraining.json"

TOKENIZER_PATH = (
    ROOT_DIR
    / "artifacts"
    / "tokenizers"
    / "character_tokenizer.json"
)

DATA_DIR = ROOT_DIR / "data" / "tokenized"


def read_json(filepath):

    return json.loads(
        filepath.read_text(encoding="utf-8")
    )


def write_json(filepath, data):

    filepath.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )


def plot_history(history, output_dir):

    if not history:
        return

    iterations = [
        row["iteration"] for row in history
    ]

    metrics = [
        ("loss", "Cross-entropy loss"),
        ("perplexity", "Perplexity"),
        ("accuracy", "Top-1 accuracy")
    ]

    for metric, label in metrics:

        train_values = [
            row["train"][metric]
            for row in history
        ]

        val_values = [
            row["val"][metric]
            for row in history
        ]

        plt.figure(figsize=(9, 5))

        plt.plot(
            iterations,
            train_values,
            marker="o",
            label="Training"
        )

        plt.plot(
            iterations,
            val_values,
            marker="o",
            label="Validation"
        )

        plt.xlabel("Completed iterations")
        plt.ylabel(label)
        plt.title(f"Sophos GPT - {label}")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{metric}_curve.png",
            dpi=150
        )

        plt.close()


@torch.no_grad()
def generate_sample(
    model,
    tokenizer,
    config,
    block_size,
    generator,
    iteration,
    output_dir
):

    rng_state = capture_rng_state(generator)

    was_training = model.training

    model.eval()

    try:

        torch.manual_seed(config["seed"] + 1000)

        prompt = config["generation_prompt"]

        context = torch.tensor(
            [tokenizer.encode(prompt)],
            dtype=torch.long,
            device=config["device"]
        )

        blocked_ids = [
            tokenizer.pad_id,
            tokenizer.unk_id,
            tokenizer.bos_id,
            tokenizer.eos_id
        ]

        for _ in range(config["generation_tokens"]):

            cropped = context[:, -block_size:]

            logits, _ = model(cropped)

            logits = (
                logits[:, -1, :]
                / config["temperature"]
            )

            logits[:, blocked_ids] = float("-inf")

            top_k = min(
                config["top_k"],
                logits.shape[-1]
            )

            values, _ = torch.topk(
                logits,
                top_k
            )

            logits = logits.masked_fill(
                logits < values[:, [-1]],
                float("-inf")
            )

            probabilities = torch.softmax(
                logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            context = torch.cat(
                (context, next_token),
                dim=1
            )

        text = tokenizer.decode(
            context[0].tolist()
        )

        filepath = (
            output_dir
            / f"sample_{iteration:06d}.txt"
        )

        filepath.write_text(
            text,
            encoding="utf-8"
        )

        print("\nGENERATED SAMPLE")
        print("-" * 60)
        print(text)
        print("-" * 60)

    finally:

        model.train(was_training)

        restore_rng_state(
            rng_state,
            generator
        )


def main():

    parser = argparse.ArgumentParser(
        description="Sophos GPT Pretraining"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    config = read_json(CONFIG_PATH)

    if args.smoke_test:

        config.update({
            "experiment_name": "sophos-gpt-smoke-test",
            "batch_size": 2,
            "max_iters": 10,
            "warmup_iters": 2,
            "eval_interval": 5,
            "eval_iters": 2,
            "checkpoint_interval": 5,
            "generation_interval": 10,
            "generation_tokens": 50
        })

    experiment_name = config["experiment_name"]

    checkpoint_dir = (
        ROOT_DIR
        / "checkpoints"
        / "gpt"
        / experiment_name
    )

    experiment_dir = (
        ROOT_DIR
        / "experiments"
        / "gpt"
        / experiment_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_path = checkpoint_dir / "latest.pt"

    if latest_path.exists() and not args.resume:

        raise FileExistsError(
            "Existing checkpoint found. "
            "Use --resume or change experiment_name."
        )

    if args.resume and not latest_path.exists():

        raise FileNotFoundError(
            "No latest checkpoint available"
        )

    torch.set_num_threads(
        config["num_threads"]
    )

    set_seed(config["seed"])

    device = torch.device(config["device"])

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA is unavailable")

    tokenizer = CharacterTokenizer.load(
        TOKENIZER_PATH
    )

    model_config = read_json(
        ROOT_DIR / config["model_config"]
    )

    metadata = read_json(
        DATA_DIR / "metadata.json"
    )

    tokenizer_hash = file_sha256(
        TOKENIZER_PATH
    )

    if metadata["tokenizer_sha256"] != tokenizer_hash:

        raise ValueError(
            "Tokenized dataset and tokenizer mismatch"
        )

    if metadata["dataset_version"] != config["dataset_version"]:

        raise ValueError(
            "Dataset version mismatch"
        )

    if model_config.get(
        "vocab_size",
        tokenizer.vocab_size
    ) != tokenizer.vocab_size:

        raise ValueError(
            "Model vocabulary mismatch"
        )

    model_config["vocab_size"] = tokenizer.vocab_size

    block_size = model_config["block_size"]

    # Exclude descriptive metadata from constructor arguments.

    constructor_parameters = inspect.signature(
        SophosGPT.__init__
    ).parameters

    model_kwargs = {
        key: value
        for key, value in model_config.items()
        if key in constructor_parameters
    }

    model = SophosGPT(
        **model_kwargs
    ).to(device)

    datasets = {

        split: LanguageModelDataset.from_file(
            DATA_DIR / f"{split}.pt",
            block_size=block_size
        )

        for split in ("train", "val")
    }

    fingerprints = {
        "tokenizer": tokenizer_hash,

        "train": file_sha256(
            DATA_DIR / "train.pt"
        ),

        "val": file_sha256(
            DATA_DIR / "val.pt"
        )
    }

    optimizer = configure_optimizer(
        model,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        betas=(
            config["beta1"],
            config["beta2"]
        )
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(config["seed"])

    iteration = 0

    history = []

    best_val_loss = float("inf")

    if args.resume:

        checkpoint = load_checkpoint(
            filepath=latest_path,
            model=model,
            optimizer=optimizer,
            generator=generator,
            expected_fingerprints=fingerprints,
            model_config=model_config,
            training_config=config
        )

        iteration = checkpoint["iteration"]

        history = checkpoint["history"]

        best_val_loss = checkpoint["best_val_loss"]

        print(
            f"Resuming from iteration {iteration}"
        )

    write_json(
        experiment_dir / "training_config.json",
        config
    )

    write_json(
        experiment_dir / "model_config.json",
        model_config
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("SOPHOS - GPT PRETRAINING")
    print("=" * 60)

    print(f"Experiment: {experiment_name}")
    print(f"Device: {device}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Context length: {block_size}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Maximum iterations: {config['max_iters']}")

    def save(name):

        save_checkpoint(
            filepath=checkpoint_dir / name,
            model=model,
            optimizer=optimizer,
            iteration=iteration,
            model_config=model_config,
            training_config=config,
            fingerprints=fingerprints,
            history=history,
            best_val_loss=best_val_loss,
            generator=generator
        )

    model.train()

    start_time = time.perf_counter()

    starting_iteration = iteration

    total_training_seconds = 0.0

    last_grad_norm = None

    while True:

        should_evaluate = (
            iteration % config["eval_interval"] == 0
            or iteration == config["max_iters"]
        )

        already_evaluated = (
            bool(history)
            and history[-1]["iteration"] == iteration
        )

        if should_evaluate and not already_evaluated:

            results = estimate_loss(
                model,
                datasets,
                batch_size=config["batch_size"],
                eval_iters=config["eval_iters"],
                device=config["device"],
                seed=config["seed"] + 100
            )

            val_loss = results["val"]["loss"]

            if not math.isfinite(val_loss):
                raise RuntimeError(
                    "Non-finite validation loss"
                )

            history.append({
                "iteration": iteration,
                "train": results["train"],
                "val": results["val"]
            })

            print(
                f"Step {iteration:5d} | "
                f"Train: {results['train']['loss']:.4f} | "
                f"Val: {val_loss:.4f} | "
                f"Val PPL: "
                f"{results['val']['perplexity']:.2f}",
                flush=True
            )

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save("best.pt")

                print("[OK] New best checkpoint")

            write_json(
                experiment_dir / "training_history.json",
                history
            )

        if (
            iteration % config["checkpoint_interval"] == 0
            or iteration == config["max_iters"]
        ):

            save("latest.pt")

        if (
            iteration % config["generation_interval"] == 0
            or iteration == config["max_iters"]
        ):

            generate_sample(
                model,
                tokenizer,
                config,
                block_size,
                generator,
                iteration,
                experiment_dir
            )

        if iteration >= config["max_iters"]:

            break

        step_start = time.perf_counter()

        lr = get_learning_rate(
            iteration=iteration,
            max_lr=config["learning_rate"],
            min_lr=config["min_learning_rate"],
            warmup_iters=config["warmup_iters"],
            max_iters=config["max_iters"]
        )

        update_learning_rate(
            optimizer,
            lr
        )

        x, y = datasets["train"].get_batch(
            batch_size=config["batch_size"],
            device=device,
            generator=generator
        )

        optimizer.zero_grad(set_to_none=True)

        logits, loss = model(x, y)

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=config["grad_clip"],
            error_if_nonfinite=True
        )

        optimizer.step()

        iteration += 1

        last_grad_norm = grad_norm.item()

        if device.type == "cuda":
            torch.cuda.synchronize()

        total_training_seconds += (
            time.perf_counter() - step_start
        )

        if iteration % 100 == 0:

            completed = iteration - starting_iteration

            tokens_processed = (
                completed
                * config["batch_size"]
                * block_size
            )

            tokens_per_second = (
                tokens_processed
                / total_training_seconds
            )

            print(
                f"Update {iteration:5d} | "
                f"Loss: {loss.item():.4f} | "
                f"LR: {lr:.7f} | "
                f"Grad norm: {last_grad_norm:.4f} | "
                f"Tokens/sec: {tokens_per_second:.0f}",
                flush=True
            )

    save("final.pt")

    plot_history(
        history,
        experiment_dir
    )

    elapsed = time.perf_counter() - start_time

    completed = iteration - starting_iteration

    tokens_processed = (
        completed
        * config["batch_size"]
        * block_size
    )

    report = {
        "experiment": experiment_name,

        "parameters": parameter_count,

        "completed_iterations": iteration,

        "session_iterations": completed,

        "session_tokens_processed": tokens_processed,

        "session_seconds": elapsed,

        "optimization_seconds": total_training_seconds,

        "tokens_per_second": (
            tokens_processed / total_training_seconds
            if total_training_seconds > 0
            else 0
        ),

        "best_val_loss": best_val_loss,

        "best_val_perplexity": math.exp(best_val_loss),

        "last_gradient_norm": last_grad_norm
    }

    write_json(
        experiment_dir / "training_report.json",
        report
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(json.dumps(report, indent=4))

    print(f"\nCheckpoints: {checkpoint_dir}")
    print(f"Experiment files: {experiment_dir}")


if __name__ == "__main__":

    main()
