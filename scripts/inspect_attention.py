
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.attention import AttentionHead


def main():

    torch.manual_seed(42)

    B = 2
    T = 8
    C = 32
    H = 16

    x = torch.randn(B, T, C)

    head = AttentionHead(
        n_embd=C,
        head_size=H,
        block_size=T,
        dropout=0.0
    )

    head.eval()

    with torch.no_grad():

        output, weights = head(
            x,
            return_attention=True
        )

    parameter_count = sum(
        p.numel()
        for p in head.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("SOPHOS - SELF-ATTENTION INSPECTION")
    print("=" * 60)

    print(f"Batch size: {B}")
    print(f"Sequence length: {T}")
    print(f"Embedding dimensions: {C}")
    print(f"Head size: {H}")

    print(
        f"Trainable parameters: "
        f"{parameter_count:,}"
    )

    print("\nTENSOR SHAPES")
    print("-" * 40)

    print(f"Input: {x.shape}")
    print(f"Output: {output.shape}")
    print(f"Attention weights: {weights.shape}")

    print("\nATTENTION MATRIX - SAMPLE 1")
    print("-" * 40)

    print(weights[0])

    print("\nROW SUMS")
    print(weights[0].sum(dim=-1))

    assert output.shape == (B, T, H)

    assert weights.shape == (B, T, T)

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(B, T),
        atol=1e-6
    )

    assert torch.count_nonzero(
        torch.triu(weights, diagonal=1)
    ).item() == 0

    print("\n[OK] Output dimensions verified")
    print("[OK] Attention rows sum to 1")
    print("[OK] Future tokens are masked")

    # Visualize the attention matrix.

    output_dir = (
        ROOT_DIR / "experiments" / "attention"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(8, 7))

    plt.imshow(
        weights[0].cpu().numpy(),
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    plt.colorbar(label="Attention weight")

    plt.xlabel("Key position")
    plt.ylabel("Query position")

    plt.title(
        "Sophos - Single-Head Causal Attention"
    )

    plt.xticks(range(T))
    plt.yticks(range(T))

    plt.tight_layout()

    filepath = (
        output_dir / "attention_matrix.png"
    )

    plt.savefig(filepath, dpi=150)

    plt.close()

    print(f"\nHeatmap saved: {filepath}")

    print("\nATTENTION INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
