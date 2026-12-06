
import sys
import json
import math
from pathlib import Path

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.gpt import SophosGPT
from src.tokenizer.character_tokenizer import CharacterTokenizer
from src.data.dataset import LanguageModelDataset


def main():

    config = json.loads(

        (ROOT_DIR / "configs/gpt.json").read_text(
            encoding="utf-8"
        )

    )

    torch.manual_seed(config["seed"])

    torch.set_num_threads(4)

    tokenizer = CharacterTokenizer.load(

        ROOT_DIR /
        "artifacts/tokenizers/character_tokenizer.json"

    )

    assert tokenizer.vocab_size == config["vocab_size"]

    model = SophosGPT(

        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_head=config["n_head"],
        n_layer=config["n_layer"],
        dropout=config["dropout"],
        expansion_factor=config["expansion_factor"],
        weight_tying=config["weight_tying"]

    )

    print("=" * 60)
    print("SOPHOS - GPT ARCHITECTURE INSPECTION")
    print("=" * 60)

    print(f"Model: {config['model_name']}")
    print(f"Vocabulary: {model.vocab_size}")
    print(f"Context length: {model.block_size}")
    print(f"Embedding dimension: {model.n_embd}")
    print(f"Attention heads: {model.n_head}")
    print(f"Transformer layers: {model.n_layer}")

    print(
        f"Trainable parameters: "
        f"{model.count_parameters():,}"
    )

    assert model.count_parameters() == 213056

    print("\nPARAMETER BREAKDOWN")
    print("-" * 40)

    for name, module in model.named_children():

        count = sum(
            p.numel()
            for p in module.parameters()
        )

        print(f"{name}: {count:,}")

    print(
        "Note: lm_head shares its weights with "
        "token_embedding_table."
    )

    assert (
        model.lm_head.weight
        is model.token_embedding_table.weight
    )

    print("[OK] Weight tying verified")

    # Load real training data

    dataset = LanguageModelDataset.from_file(

        ROOT_DIR / "data/tokenized/train.pt",
        block_size=config["block_size"]

    )

    generator = torch.Generator().manual_seed(42)

    x, y = dataset.get_batch(

        batch_size=2,
        device="cpu",
        generator=generator

    )

    model.eval()

    with torch.no_grad():

        logits, loss, attention_maps = model(
            x,
            y,
            return_attention=True
        )

    print("\nFORWARD PASS")
    print("-" * 40)

    print(f"Input shape: {x.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.6f}")

    print(
        f"Uniform prediction loss: "
        f"{math.log(model.vocab_size):.6f}"
    )

    print(
        f"Initial perplexity: "
        f"{math.exp(loss.item()):.4f}"
    )

    assert logits.shape == (
        2, 128, tokenizer.vocab_size
    )

    assert torch.isfinite(logits).all()

    assert torch.isfinite(loss)

    print("[OK] Forward pass verified")

    print("\nATTENTION MAPS")
    print("-" * 40)

    assert len(attention_maps) == model.n_layer

    for i, weights in enumerate(attention_maps):

        print(f"Layer {i + 1}: {weights.shape}")

        assert weights.shape == (
            2, 4, 128, 128
        )

        assert torch.allclose(
            weights.sum(dim=-1),
            torch.ones_like(weights.sum(dim=-1)),
            atol=1e-6
        )

        assert torch.count_nonzero(
            torch.triu(weights, diagonal=1)
        ).item() == 0

    print("[OK] Attention maps verified")

    # End-to-end causality test

    modified_x = x.clone()

    modified_x[:, 64:] = torch.randint(
        0,
        model.vocab_size,
        (2, 64)
    )

    with torch.no_grad():

        modified_logits, _ = model(modified_x)

    assert torch.allclose(

        logits[:, :64, :],
        modified_logits[:, :64, :],
        atol=1e-6

    )

    print("[OK] End-to-end causality verified")

    # Backward pass

    model.train()

    model.zero_grad(set_to_none=True)

    _, loss = model(x, y)

    loss.backward()

    for name, parameter in model.named_parameters():

        assert parameter.grad is not None, name

        assert torch.isfinite(
            parameter.grad
        ).all(), name

    print("\n[OK] All parameters receive finite gradients")

    # Untrained text generation

    prompt = "Zeus"

    context = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long
    )

    generated = model.generate(

        context,
        max_new_tokens=200,
        temperature=1.0,
        blocked_token_ids=[
            tokenizer.pad_id,
            tokenizer.unk_id,
            tokenizer.bos_id,
            tokenizer.eos_id
        ]

    )

    text = tokenizer.decode(
        generated[0].tolist()
    )

    assert generated.shape == (1, 204)

    print("\nUNTRAINED GENERATED TEXT")
    print("-" * 40)
    print(text)

    print("\nGPT ARCHITECTURE INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
