
import hashlib
import random
from pathlib import Path

import numpy as np
import torch


def file_sha256(filepath):

    hasher = hashlib.sha256()

    with open(filepath, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def capture_rng_state(generator):

    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),

        "numpy": (
            numpy_state[0],
            numpy_state[1].tolist(),
            numpy_state[2],
            numpy_state[3],
            numpy_state[4]
        ),

        "torch": torch.get_rng_state(),

        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),

        "train_generator": generator.get_state()
    }


def restore_rng_state(state, generator):

    random.setstate(state["python"])

    numpy_state = state["numpy"]

    np.random.set_state((
        numpy_state[0],
        np.array(numpy_state[1], dtype=np.uint32),
        numpy_state[2],
        numpy_state[3],
        numpy_state[4]
    ))

    torch.set_rng_state(state["torch"].cpu())

    if (
        torch.cuda.is_available()
        and state["cuda"] is not None
    ):
        torch.cuda.set_rng_state_all(
            [s.cpu() for s in state["cuda"]]
        )

    generator.set_state(
        state["train_generator"].cpu()
    )


def save_checkpoint(
    filepath,
    model,
    optimizer,
    iteration,
    model_config,
    training_config,
    fingerprints,
    history,
    best_val_loss,
    generator
):

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "format_version": 1,

        "iteration": iteration,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "model_config": model_config,

        "training_config": training_config,

        "fingerprints": fingerprints,

        "history": history,

        "best_val_loss": best_val_loss,

        "rng_state": capture_rng_state(generator)
    }

    temporary_path = filepath.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    temporary_path.replace(filepath)


def load_checkpoint(
    filepath,
    model,
    optimizer,
    generator,
    expected_fingerprints,
    model_config,
    training_config
):

    checkpoint = torch.load(
        filepath,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["format_version"] != 1:
        raise ValueError(
            "Unsupported checkpoint format"
        )

    if checkpoint["fingerprints"] != expected_fingerprints:
        raise ValueError(
            "Dataset or tokenizer mismatch"
        )

    if checkpoint["model_config"] != model_config:
        raise ValueError(
            "Model configuration mismatch"
        )

    if checkpoint["training_config"] != training_config:
        raise ValueError(
            "Training configuration mismatch"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    restore_rng_state(
        checkpoint["rng_state"],
        generator
    )

    return checkpoint
