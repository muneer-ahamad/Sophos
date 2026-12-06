
import sys
import json
import time
import statistics
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset
from src.training.utils import (
    set_seed,
    configure_optimizer
)


def benchmark(dataset, batch_size, num_threads):

    torch.set_num_threads(num_threads)
    set_seed(42)

    model = SophosGPT(
        vocab_size=87,
        block_size=128,
        n_embd=64,
        n_head=4,
        n_layer=4,
        dropout=0.1
    )

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    generator = torch.Generator().manual_seed(42)

    model.train()

    warmup_steps = 5
    measured_steps = 20

    durations = []

    for step in range(warmup_steps + measured_steps):

        start = time.perf_counter()

        x, y = dataset.get_batch(
            batch_size=batch_size,
            device="cpu",
            generator=generator
        )

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        elapsed = time.perf_counter() - start

        if step >= warmup_steps:
            durations.append(elapsed)

    mean_step_time = statistics.mean(durations)
    median_step_time = statistics.median(durations)

    tokens_per_step = batch_size * 128

    throughput = tokens_per_step / mean_step_time

    # Fixed token budget for fair throughput comparison.
    target_tokens = 10_240_000

    return {
        "batch_size": batch_size,
        "num_threads": num_threads,
        "tokens_per_step": tokens_per_step,
        "mean_step_seconds": mean_step_time,
        "median_step_seconds": median_step_time,
        "tokens_per_second": throughput,
        "estimated_hours_fixed_budget": (
            target_tokens / throughput / 3600
        ),
        "estimated_hours_5000_steps": (
            mean_step_time * 5000 / 3600
        )
    }


def main():

    output_dir = ROOT_DIR / "experiments/sanity_checks"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = LanguageModelDataset.from_file(
        ROOT_DIR / "data/tokenized/train.pt",
        block_size=128
    )

    batch_sizes = [1, 2, 4, 8, 16, 32]
    thread_counts = [2, 4]

    results = []

    print("=" * 75)
    print("SOPHOS - CPU TRAINING BENCHMARK")
    print("=" * 75)

    print(
        f"{'Batch':>6} "
        f"{'Threads':>8} "
        f"{'ms/step':>12} "
        f"{'Tokens/sec':>14} "
        f"{'Budget hours':>15}"
    )

    print("-" * 75)

    for threads in thread_counts:

        for batch_size in batch_sizes:

            result = benchmark(
                dataset,
                batch_size,
                threads
            )

            results.append(result)

            print(
                f"{batch_size:>6} "
                f"{threads:>8} "
                f"{result['mean_step_seconds'] * 1000:>12.2f} "
                f"{result['tokens_per_second']:>14.2f} "
                f"{result['estimated_hours_fixed_budget']:>15.3f}",
                flush=True
            )

    ranked = sorted(
        results,
        key=lambda row: row["tokens_per_second"],
        reverse=True
    )

    best = ranked[0]

    report = {
        "device": "cpu",
        "model_parameters": 213056,
        "context_length": 128,
        "target_tokens": 10_240_000,
        "best_configuration": best,
        "results": ranked
    }

    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    plt.figure(figsize=(9, 5))

    for threads in thread_counts:

        subset = [
            row for row in results
            if row["num_threads"] == threads
        ]

        plt.plot(
            [row["batch_size"] for row in subset],
            [row["tokens_per_second"] for row in subset],
            marker="o",
            label=f"{threads} CPU threads"
        )

    plt.xlabel("Batch size")
    plt.ylabel("Tokens per second")
    plt.title("Sophos GPT - CPU Training Throughput")
    plt.xticks(batch_sizes)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "benchmark_throughput.png",
        dpi=150
    )

    plt.close()

    print("\nFASTEST CONFIGURATION")
    print("-" * 40)
    print(json.dumps(best, indent=4))

    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
