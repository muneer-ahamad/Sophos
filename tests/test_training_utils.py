
import math

import pytest
import torch

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset

from src.training.utils import (
    set_seed,
    get_learning_rate,
    update_learning_rate,
    configure_optimizer,
    estimate_loss
)


@pytest.fixture
def model():

    set_seed(42)

    return SophosGPT(
        vocab_size=87,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.1
    )


def lr_at(step):

    return get_learning_rate(
        iteration=step,
        max_lr=0.001,
        min_lr=0.0001,
        warmup_iters=200,
        max_iters=5000
    )


def test_seed_reproducibility():

    set_seed(42)
    a = torch.randn(10)

    set_seed(42)
    b = torch.randn(10)

    assert torch.equal(a, b)


def test_initial_learning_rate():

    assert lr_at(0) == pytest.approx(
        0.001 / 200
    )


def test_warmup_increases():

    assert lr_at(0) < lr_at(100)

    assert lr_at(100) < lr_at(199)


def test_peak_learning_rate():

    assert lr_at(200) == pytest.approx(
        0.001
    )


def test_cosine_decay():

    assert lr_at(500) > lr_at(2500)

    assert lr_at(2500) > lr_at(4500)


def test_final_learning_rate():

    assert lr_at(5000) == pytest.approx(
        0.0001
    )


def test_after_training_learning_rate():

    assert lr_at(6000) == pytest.approx(
        0.0001
    )


def test_learning_rate_bounds():

    for step in range(200, 5001, 100):

        assert 0.0001 <= lr_at(step) <= 0.001


def test_invalid_iteration():

    with pytest.raises(ValueError):

        lr_at(-1)


def test_invalid_warmup():

    with pytest.raises(ValueError):

        get_learning_rate(
            iteration=0,
            max_lr=0.001,
            min_lr=0.0001,
            warmup_iters=5000,
            max_iters=5000
        )


def test_optimizer_type(model):

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    assert isinstance(
        optimizer,
        torch.optim.AdamW
    )


def test_optimizer_parameter_groups(model):

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    assert len(optimizer.param_groups) == 2

    for group in optimizer.param_groups:

        for parameter in group["params"]:

            if parameter.ndim >= 2:

                assert group["weight_decay"] == 0.1

            else:

                assert group["weight_decay"] == 0.0


def test_no_duplicate_parameters(model):

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    parameters = [

        parameter

        for group in optimizer.param_groups

        for parameter in group["params"]

    ]

    parameter_ids = [
        id(parameter)
        for parameter in parameters
    ]

    assert len(parameter_ids) == len(
        set(parameter_ids)
    )

    assert sum(
        p.numel() for p in parameters
    ) == model.count_parameters()


def test_update_learning_rate(model):

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    update_learning_rate(
        optimizer,
        0.0005
    )

    for group in optimizer.param_groups:

        assert group["lr"] == 0.0005


@pytest.fixture
def datasets():

    return {

        "train": LanguageModelDataset(
            torch.randint(0, 87, (256,)),
            block_size=16
        ),

        "val": LanguageModelDataset(
            torch.randint(0, 87, (128,)),
            block_size=16
        )

    }


def test_estimate_loss(model, datasets):

    results = estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=3,
        device="cpu"
    )

    assert set(results) == {"train", "val"}

    for metrics in results.values():

        assert math.isfinite(metrics["loss"])

        assert metrics["loss"] >= 0

        assert metrics["perplexity"] == pytest.approx(
            math.exp(metrics["loss"])
        )

        assert 0 <= metrics["accuracy"] <= 1

        assert metrics["evaluated_tokens"] == 96


def test_evaluation_reproducibility(
    model,
    datasets
):

    results1 = estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=3,
        device="cpu",
        seed=42
    )

    results2 = estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=3,
        device="cpu",
        seed=42
    )

    assert results1 == results2


def test_evaluation_restores_training_mode(
    model,
    datasets
):

    model.train()

    estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=2,
        device="cpu"
    )

    assert model.training


def test_evaluation_preserves_eval_mode(
    model,
    datasets
):

    model.eval()

    estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=2,
        device="cpu"
    )

    assert not model.training


def test_evaluation_does_not_compute_gradients(
    model,
    datasets
):

    model.zero_grad(set_to_none=True)

    estimate_loss(
        model,
        datasets,
        batch_size=2,
        eval_iters=2,
        device="cpu"
    )

    for parameter in model.parameters():

        assert parameter.grad is None
