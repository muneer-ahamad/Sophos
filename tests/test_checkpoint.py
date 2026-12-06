
import random

import numpy as np
import pytest
import torch

from src.model.gpt import SophosGPT

from src.training.checkpoint import (
    file_sha256,
    capture_rng_state,
    restore_rng_state,
    save_checkpoint,
    load_checkpoint
)


@pytest.fixture
def setup():

    model = SophosGPT(
        vocab_size=87,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.1
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    generator = torch.Generator().manual_seed(42)

    return model, optimizer, generator


def test_file_hash(tmp_path):

    filepath = tmp_path / "example.txt"

    filepath.write_text("Zeus", encoding="utf-8")

    first_hash = file_sha256(filepath)

    assert len(first_hash) == 64

    filepath.write_text("Athena", encoding="utf-8")

    assert file_sha256(filepath) != first_hash


def test_rng_restoration(setup):

    _, _, generator = setup

    state = capture_rng_state(generator)

    python_value = random.random()

    numpy_value = np.random.rand()

    torch_value = torch.rand(5)

    generator_value = torch.rand(
        5,
        generator=generator
    )

    restore_rng_state(state, generator)

    assert random.random() == python_value

    assert np.random.rand() == numpy_value

    assert torch.equal(
        torch.rand(5),
        torch_value
    )

    assert torch.equal(
        torch.rand(5, generator=generator),
        generator_value
    )


def create_checkpoint(tmp_path, setup):

    model, optimizer, generator = setup

    filepath = tmp_path / "checkpoint.pt"

    x = torch.randint(0, 87, (2, 16))
    y = torch.randint(0, 87, (2, 16))

    optimizer.zero_grad()

    _, loss = model(x, y)

    loss.backward()

    optimizer.step()

    save_checkpoint(
        filepath=filepath,
        model=model,
        optimizer=optimizer,
        iteration=10,
        model_config={"vocab_size": 87},
        training_config={"seed": 42},
        fingerprints={"train": "abc"},
        history=[{"iteration": 10}],
        best_val_loss=2.5,
        generator=generator
    )

    return filepath


def restore(filepath, setup, fingerprints=None):

    model, optimizer, generator = setup

    return load_checkpoint(
        filepath=filepath,
        model=model,
        optimizer=optimizer,
        generator=generator,
        expected_fingerprints=(
            {"train": "abc"}
            if fingerprints is None
            else fingerprints
        ),
        model_config={"vocab_size": 87},
        training_config={"seed": 42}
    )


def test_checkpoint_creation(tmp_path, setup):

    filepath = create_checkpoint(
        tmp_path,
        setup
    )

    assert filepath.exists()

    assert not filepath.with_suffix(".tmp").exists()


def test_checkpoint_round_trip(tmp_path, setup):

    model, optimizer, _ = setup

    filepath = create_checkpoint(
        tmp_path,
        setup
    )

    original_weights = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    with torch.no_grad():

        for parameter in model.parameters():

            parameter.add_(1.0)

    checkpoint = restore(filepath, setup)

    assert checkpoint["iteration"] == 10

    assert checkpoint["best_val_loss"] == 2.5

    assert checkpoint["history"] == [
        {"iteration": 10}
    ]

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            original_weights[name]
        )

    assert len(optimizer.state) > 0


def test_fingerprint_mismatch(tmp_path, setup):

    filepath = create_checkpoint(
        tmp_path,
        setup
    )

    with pytest.raises(
        ValueError,
        match="Dataset or tokenizer mismatch"
    ):

        restore(
            filepath,
            setup,
            fingerprints={"train": "different"}
        )


def test_checkpoint_replacement(tmp_path, setup):

    filepath = create_checkpoint(
        tmp_path,
        setup
    )

    create_checkpoint(
        tmp_path,
        setup
    )

    checkpoint = restore(filepath, setup)

    assert checkpoint["iteration"] == 10

    assert not filepath.with_suffix(".tmp").exists()
