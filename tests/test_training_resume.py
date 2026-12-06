
import pytest
import torch

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset

from src.training.utils import (
    set_seed,
    configure_optimizer,
    get_learning_rate,
    update_learning_rate
)

from src.training.checkpoint import (
    save_checkpoint,
    load_checkpoint
)


MODEL_CONFIG = {
    "vocab_size": 87,
    "block_size": 16,
    "n_embd": 32,
    "n_head": 4,
    "n_layer": 2,
    "dropout": 0.1
}

TRAINING_CONFIG = {
    "seed": 42,
    "batch_size": 2,
    "max_iters": 10,
    "warmup_iters": 2
}

FINGERPRINTS = {
    "train": "synthetic-test-dataset"
}


def create_system():

    set_seed(42)

    model = SophosGPT(**MODEL_CONFIG)

    optimizer = configure_optimizer(
        model,
        learning_rate=0.001,
        weight_decay=0.1
    )

    generator = torch.Generator().manual_seed(42)

    return model, optimizer, generator


def train_steps(
    model,
    optimizer,
    generator,
    dataset,
    start,
    end
):

    model.train()

    losses = []

    for iteration in range(start, end):

        lr = get_learning_rate(
            iteration=iteration,
            max_lr=0.001,
            min_lr=0.0001,
            warmup_iters=2,
            max_iters=10
        )

        update_learning_rate(optimizer, lr)

        x, y = dataset.get_batch(
            batch_size=2,
            device="cpu",
            generator=generator
        )

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        losses.append(loss.item())

    return losses


@pytest.fixture
def continuation_results(tmp_path):

    dataset = LanguageModelDataset(
        torch.arange(1024, dtype=torch.long) % 87,
        block_size=16
    )

    # Experiment A: uninterrupted training.

    model_a, optimizer_a, generator_a = create_system()

    losses_a = train_steps(
        model_a,
        optimizer_a,
        generator_a,
        dataset,
        start=0,
        end=10
    )

    # Experiment B: interrupted training.

    model_b, optimizer_b, generator_b = create_system()

    losses_b1 = train_steps(
        model_b,
        optimizer_b,
        generator_b,
        dataset,
        start=0,
        end=5
    )

    filepath = tmp_path / "resume.pt"

    save_checkpoint(
        filepath=filepath,
        model=model_b,
        optimizer=optimizer_b,
        iteration=5,
        model_config=MODEL_CONFIG,
        training_config=TRAINING_CONFIG,
        fingerprints=FINGERPRINTS,
        history=[],
        best_val_loss=3.0,
        generator=generator_b
    )

    # Simulate restarting the Python process.

    model_c, optimizer_c, generator_c = create_system()

    checkpoint = load_checkpoint(
        filepath=filepath,
        model=model_c,
        optimizer=optimizer_c,
        generator=generator_c,
        expected_fingerprints=FINGERPRINTS,
        model_config=MODEL_CONFIG,
        training_config=TRAINING_CONFIG
    )

    losses_b2 = train_steps(
        model_c,
        optimizer_c,
        generator_c,
        dataset,
        start=checkpoint["iteration"],
        end=10
    )

    return {
        "model_a": model_a,
        "model_c": model_c,
        "optimizer_a": optimizer_a,
        "optimizer_c": optimizer_c,
        "generator_a": generator_a,
        "generator_c": generator_c,
        "losses_a": losses_a,
        "losses_b": losses_b1 + losses_b2,
        "dataset": dataset
    }


def test_resumed_model_weights(continuation_results):

    results = continuation_results

    state_a = results["model_a"].state_dict()
    state_c = results["model_c"].state_dict()

    for name in state_a:

        assert torch.equal(
            state_a[name],
            state_c[name]
        ), name


def test_resumed_training_losses(continuation_results):

    results = continuation_results

    assert results["losses_a"] == results["losses_b"]


def test_resumed_optimizer_state(continuation_results):

    results = continuation_results

    state_a = results["optimizer_a"].state_dict()
    state_c = results["optimizer_c"].state_dict()

    assert state_a["param_groups"] == state_c["param_groups"]

    assert state_a["state"].keys() == state_c["state"].keys()

    for parameter_id in state_a["state"]:

        for key, value in state_a["state"][parameter_id].items():

            restored = state_c["state"][parameter_id][key]

            if torch.is_tensor(value):

                assert torch.equal(value, restored)

            else:

                assert value == restored


def test_resumed_batch_sampling(continuation_results):

    results = continuation_results

    dataset = results["dataset"]

    x_a, y_a = dataset.get_batch(
        batch_size=2,
        generator=results["generator_a"]
    )

    x_c, y_c = dataset.get_batch(
        batch_size=2,
        generator=results["generator_c"]
    )

    assert torch.equal(x_a, x_c)
    assert torch.equal(y_a, y_c)
