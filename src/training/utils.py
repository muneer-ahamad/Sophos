
import math
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_learning_rate(
    iteration: int,
    max_lr: float,
    min_lr: float,
    warmup_iters: int,
    max_iters: int
) -> float:

    if iteration < 0:
        raise ValueError("Iteration cannot be negative")

    if not 0 < min_lr <= max_lr:
        raise ValueError("Invalid learning rate range")

    if not 0 <= warmup_iters < max_iters:
        raise ValueError("Invalid warmup configuration")

    # Linear warmup

    if iteration < warmup_iters:

        return max_lr * (
            iteration + 1
        ) / warmup_iters

    # Minimum learning rate after training

    if iteration >= max_iters:

        return min_lr

    # Cosine decay

    decay_ratio = (
        iteration - warmup_iters
    ) / (
        max_iters - warmup_iters
    )

    coefficient = 0.5 * (
        1.0 + math.cos(
            math.pi * decay_ratio
        )
    )

    return min_lr + coefficient * (
        max_lr - min_lr
    )


def update_learning_rate(optimizer, lr: float):

    for group in optimizer.param_groups:

        group["lr"] = lr


def configure_optimizer(
    model,
    learning_rate: float,
    weight_decay: float,
    betas: tuple = (0.9, 0.95)
):

    decay_params = []
    no_decay_params = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.ndim >= 2:

            decay_params.append(parameter)

        else:

            no_decay_params.append(parameter)

    parameter_groups = [

        {
            "params": decay_params,
            "weight_decay": weight_decay
        },

        {
            "params": no_decay_params,
            "weight_decay": 0.0
        }

    ]

    optimizer = torch.optim.AdamW(

        parameter_groups,
        lr=learning_rate,
        betas=betas

    )

    return optimizer


@torch.no_grad()
def estimate_loss(
    model,
    datasets,
    batch_size: int,
    eval_iters: int,
    device: str,
    seed: int = 42
):

    if eval_iters <= 0:
        raise ValueError(
            "Evaluation iterations must be positive"
        )

    results = {}

    was_training = model.training

    model.eval()

    try:

        for split, dataset in datasets.items():

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(seed)

            total_loss = 0.0
            total_correct = 0
            total_tokens = 0

            for _ in range(eval_iters):

                x, y = dataset.get_batch(
                    batch_size=batch_size,
                    device=device,
                    generator=generator
                )

                logits, loss = model(x, y)

                predictions = logits.argmax(dim=-1)

                total_loss += (
                    loss.item() * y.numel()
                )

                total_correct += (
                    predictions == y
                ).sum().item()

                total_tokens += y.numel()

            mean_loss = total_loss / total_tokens

            results[split] = {

                "loss": mean_loss,

                "perplexity": math.exp(mean_loss),

                "accuracy": (
                    total_correct / total_tokens
                ),

                "evaluated_tokens": total_tokens

            }

    finally:

        model.train(was_training)

    return results
