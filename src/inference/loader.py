
import inspect
from pathlib import Path

import torch

from src.model.gpt import SophosGPT
from src.tokenizer.character_tokenizer import CharacterTokenizer
from src.training.checkpoint import file_sha256


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT = (
    ROOT_DIR /
    "checkpoints/gpt/sophos-gpt-character-v1/best.pt"
)

DEFAULT_TOKENIZER = (
    ROOT_DIR /
    "artifacts/tokenizers/character_tokenizer.json"
)


def load_gpt(
    checkpoint_path=DEFAULT_CHECKPOINT,
    tokenizer_path=DEFAULT_TOKENIZER,
    device="cpu"
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    tokenizer = CharacterTokenizer.load(
        tokenizer_path
    )

    actual_hash = file_sha256(tokenizer_path)

    expected_hash = checkpoint["fingerprints"]["tokenizer"]

    if actual_hash != expected_hash:

        raise ValueError("Tokenizer fingerprint mismatch")

    config = checkpoint["model_config"]

    if config["vocab_size"] != tokenizer.vocab_size:

        raise ValueError("Vocabulary size mismatch")

    parameters = inspect.signature(
        SophosGPT.__init__
    ).parameters

    kwargs = {
        key: value
        for key, value in config.items()
        if key in parameters
    }

    model = SophosGPT(**kwargs)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model, tokenizer, checkpoint
