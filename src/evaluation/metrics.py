
import math

import torch
import torch.nn.functional as F


def build_metrics(
    total_loss,
    total_correct,
    total_tokens,
    unknown_tokens=0
):

    if total_tokens <= 0:

        raise ValueError("No evaluated tokens")

    mean_loss = total_loss / total_tokens

    return {
        "evaluated_tokens": total_tokens,
        "cross_entropy": mean_loss,
        "perplexity": math.exp(mean_loss),
        "bits_per_token": mean_loss / math.log(2),
        "accuracy": total_correct / total_tokens,
        "unknown_tokens": unknown_tokens
    }


@torch.no_grad()
def evaluate_language_model(
    model,
    tokens,
    block_size=128,
    stride=64,
    batch_size=16,
    device="cpu",
    unk_id=None
):

    if tokens.ndim != 1:

        raise ValueError("Tokens must be one-dimensional")

    if tokens.dtype != torch.long:

        raise ValueError("Tokens must use torch.long")

    if len(tokens) < 2:

        raise ValueError("At least two tokens required")

    if not 1 <= stride <= block_size:

        raise ValueError("Invalid stride")

    if batch_size <= 0:

        raise ValueError("Invalid batch size")

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    unknown_tokens = 0

    was_training = model.training

    model.eval()

    # Each target position is evaluated once.
    target_count = len(tokens) - 1

    windows = []

    previous_end = 0

    while previous_end < target_count:

        end = min(
            previous_end + stride,
            target_count
        )

        start = max(0, end - block_size)

        score_from = previous_end - start

        windows.append(
            (start, end, score_from)
        )

        previous_end = end

    def process_batch(window_batch):

        nonlocal total_loss
        nonlocal total_correct
        nonlocal total_tokens
        nonlocal unknown_tokens

        max_length = max(
            end - start
            for start, end, _ in window_batch
        )

        x = torch.zeros(
            len(window_batch),
            max_length,
            dtype=torch.long
        )

        y = torch.zeros_like(x)

        mask = torch.zeros(
            x.shape,
            dtype=torch.bool
        )

        for i, (start, end, score_from) in enumerate(
            window_batch
        ):

            length = end - start

            x[i, :length] = tokens[start:end]

            y[i, :length] = tokens[start + 1:end + 1]

            mask[i, score_from:length] = True

        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        logits, _ = model(x)

        scored_logits = logits[mask]
        scored_targets = y[mask]

        loss = F.cross_entropy(
            scored_logits,
            scored_targets,
            reduction="sum"
        )

        predictions = scored_logits.argmax(dim=-1)

        total_loss += loss.item()

        total_correct += (
            predictions == scored_targets
        ).sum().item()

        total_tokens += scored_targets.numel()

        if unk_id is not None:

            unknown_tokens += (
                scored_targets == unk_id
            ).sum().item()

    try:

        for offset in range(
            0, len(windows), batch_size
        ):

            process_batch(
                windows[offset:offset + batch_size]
            )

    finally:

        model.train(was_training)

    if total_tokens != target_count:

        raise RuntimeError(
            "Incorrect evaluation token count"
        )

    return build_metrics(
        total_loss,
        total_correct,
        total_tokens,
        unknown_tokens
    )
