
import sys
import json
import math
import inspect
import time

from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.model.gpt import SophosGPT

from src.data.dataset import LanguageModelDataset

from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer


def main():

    torch.manual_seed(42)

    torch.set_num_threads(2)

    config = json.loads(
        (
            ROOT / "configs/gpt_v2.json"
        ).read_text(encoding="utf-8")
    )

    metadata = json.loads(
        (
            ROOT / "data/v2/tokenized/metadata.json"
        ).read_text(encoding="utf-8")
    )

    tokenizer = BPETokenizer.load(
        ROOT / metadata["tokenizer_path"]
    )

    assert (
        tokenizer.vocab_size
        == config["vocab_size"]
    )

    signature = inspect.signature(
        SophosGPT.__init__
    )

    kwargs = {
        key: value
        for key, value in config.items()
        if key in signature.parameters
    }

    model = SophosGPT(**kwargs)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 70)
    print("SOPHOS GPT V2 - ARCHITECTURE TEST")
    print("=" * 70)

    print(f"Parameters: {parameters:,}")

    print(
        f"Model weights: "
        f"{parameters * 4 / 1024**2:.2f} MiB"
    )

    print(
        f"Context length: {config['block_size']}"
    )

    print(
        f"Vocabulary: {tokenizer.vocab_size}"
    )

    dataset = LanguageModelDataset.from_file(
        ROOT / "data/v2/tokenized/train.pt",
        block_size=config["block_size"]
    )

    x, y = dataset.get_batch(
        batch_size=2,
        device="cpu"
    )

    print(f"Input shape: {tuple(x.shape)}")
    print(f"Target shape: {tuple(y.shape)}")

    start = time.perf_counter()

    logits, loss = model(x, y)

    assert logits.shape == (
        2,
        config["block_size"],
        config["vocab_size"]
    )

    assert torch.isfinite(loss)

    print(
        f"Logits shape: {tuple(logits.shape)}"
    )

    print(
        f"Initial loss: {loss.item():.6f}"
    )

    print(
        f"Uniform baseline: "
        f"{math.log(tokenizer.vocab_size):.6f}"
    )

    loss.backward()

    for name, parameter in (
        model.named_parameters()
    ):

        if parameter.requires_grad:

            assert parameter.grad is not None, name

            assert torch.isfinite(
                parameter.grad
            ).all(), name

    elapsed = time.perf_counter() - start

    print(
        f"Forward + backward: {elapsed:.3f}s"
    )

    print("Gradient check: PASSED")

    # Check causal independence.
    model.eval()

    with torch.no_grad():

        original, _ = model(x)

        modified = x.clone()

        modified[:, 256:] = (
            modified[:, 256:] + 1
        ) % tokenizer.vocab_size

        changed, _ = model(modified)

        assert torch.allclose(
            original[:, :256],
            changed[:, :256],
            atol=1e-5,
            rtol=1e-4
        )

    print("Causal masking: PASSED")

    prompt = torch.tensor(
        [tokenizer.encode(
            "Zeus",
            add_bos=True
        )],
        dtype=torch.long
    )

    generated = model.generate(
        prompt,
        max_new_tokens=30,
        temperature=0.8,
        top_k=30,
        blocked_token_ids=[
            tokenizer.pad_id,
            tokenizer.unk_id,
            tokenizer.bos_id
        ]
    )

    print("\nRandom model generation:")

    print(
        tokenizer.decode(
            generated[0].tolist()
        )
    )

    print("\nALL ARCHITECTURE CHECKS PASSED")


if __name__ == "__main__":

    main()
