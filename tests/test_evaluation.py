
import math

import pytest
import torch
import torch.nn as nn

from src.model.bigram import BigramLanguageModel
from src.model.gpt import SophosGPT

from src.evaluation.metrics import (
    build_metrics,
    evaluate_language_model
)


class UniformModel(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.vocab_size = vocab_size

    def forward(self, x, targets=None):

        B, T = x.shape

        logits = torch.zeros(
            B,
            T,
            self.vocab_size,
            device=x.device
        )

        return logits, None


@pytest.fixture
def tokens():

    generator = torch.Generator().manual_seed(42)

    return torch.randint(
        0, 87,
        (257,),
        generator=generator
    )


def test_metric_calculation():

    metrics = build_metrics(
        total_loss=20,
        total_correct=5,
        total_tokens=10
    )

    assert metrics["cross_entropy"] == 2

    assert metrics["perplexity"] == pytest.approx(
        math.exp(2)
    )

    assert metrics["accuracy"] == 0.5


def test_uniform_prediction_loss(tokens):

    model = UniformModel(87)

    metrics = evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=16,
        batch_size=4
    )

    assert metrics["cross_entropy"] == pytest.approx(
        math.log(87),
        abs=1e-5
    )


@pytest.mark.parametrize(
    "stride",
    [1, 8, 16, 32]
)
def test_every_target_counted(tokens, stride):

    metrics = evaluate_language_model(
        UniformModel(87),
        tokens,
        block_size=32,
        stride=stride
    )

    assert metrics["evaluated_tokens"] == len(tokens) - 1


def test_unknown_token_count():

    tokens = torch.tensor(
        [1, 2, 1, 3, 1],
        dtype=torch.long
    )

    metrics = evaluate_language_model(
        UniformModel(87),
        tokens,
        block_size=4,
        stride=2,
        unk_id=1
    )

    assert metrics["unknown_tokens"] == 2


def test_short_sequence():

    metrics = evaluate_language_model(
        UniformModel(87),
        torch.tensor([4, 5]),
        block_size=32,
        stride=16
    )

    assert metrics["evaluated_tokens"] == 1


def test_invalid_stride(tokens):

    with pytest.raises(ValueError):

        evaluate_language_model(
            UniformModel(87),
            tokens,
            block_size=32,
            stride=64
        )


def test_invalid_batch_size(tokens):

    with pytest.raises(ValueError):

        evaluate_language_model(
            UniformModel(87),
            tokens,
            batch_size=0
        )


def test_bigram_stride_independence(tokens):

    model = BigramLanguageModel(87)

    result1 = evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=8
    )

    result2 = evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=32
    )

    assert result1["cross_entropy"] == pytest.approx(
        result2["cross_entropy"],
        abs=1e-6
    )

    assert result1["accuracy"] == result2["accuracy"]


def test_bigram_matches_direct_evaluation(tokens):

    model = BigramLanguageModel(87)

    x = tokens[:-1].unsqueeze(0)
    y = tokens[1:].unsqueeze(0)

    with torch.no_grad():

        _, expected_loss = model(x, y)

    metrics = evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=16
    )

    assert metrics["cross_entropy"] == pytest.approx(
        expected_loss.item(),
        abs=1e-6
    )


def test_gpt_evaluation(tokens):

    model = SophosGPT(
        vocab_size=87,
        block_size=32,
        n_embd=32,
        n_head=4,
        n_layer=2
    )

    metrics = evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=16
    )

    assert math.isfinite(metrics["cross_entropy"])

    assert 0 <= metrics["accuracy"] <= 1

    assert metrics["evaluated_tokens"] == 256


def test_training_mode_restored(tokens):

    model = UniformModel(87)

    model.train()

    evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=16
    )

    assert model.training


def test_no_gradients(tokens):

    model = BigramLanguageModel(87)

    evaluate_language_model(
        model,
        tokens,
        block_size=32,
        stride=16
    )

    assert all(
        p.grad is None
        for p in model.parameters()
    )
