
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.attention import MultiHeadAttention


@torch.no_grad()
def main():

    torch.manual_seed(42)

    B = 2
    T = 8
    C = 64
    N_HEAD = 4

    x = torch.randn(B, T, C)

    model = MultiHeadAttention(
        n_embd=C,
        n_head=N_HEAD,
        block_size=T,
        dropout=0.0
    )

    model.eval()

    output, weights = model(
        x,
        return_attention=True
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 60)
    print("SOPHOS - MULTI-HEAD ATTENTION INSPECTION")
    print("=" * 60)

    print(f"Batch size: {B}")
    print(f"Sequence length: {T}")
    print(f"Embedding dimension: {C}")
    print(f"Number of heads: {N_HEAD}")
    print(f"Head size: {model.head_size}")
    print(f"Trainable parameters: {parameters:,}")

    print("\nTENSOR SHAPES")
    print("-" * 40)

    print(f"Input: {x.shape}")
    print(f"Output: {output.shape}")
    print(f"Attention weights: {weights.shape}")

    assert output.shape == (B, T, C)

    assert weights.shape == (
        B, N_HEAD, T, T
    )

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(B, N_HEAD, T),
        atol=1e-6
    )

    assert torch.count_nonzero(
        torch.triu(weights, diagonal=1)
    ).item() == 0

    print("\n[OK] Output dimensions verified")
    print("[OK] All attention rows sum to 1")
    print("[OK] Future tokens masked in every head")

    print("\nHEAD COMPARISON")
    print("-" * 40)

    for i in range(N_HEAD):

        print(f"\nHead {i + 1}")
        print(weights[0, i])

    print("\nMEAN ABSOLUTE DIFFERENCE BETWEEN HEADS")
    print("-" * 40)

    for i in range(N_HEAD):

        for j in range(i + 1, N_HEAD):

            difference = (
                weights[0, i] - weights[0, j]
            ).abs().mean().item()

            print(
                f"Head {i + 1} vs Head {j + 1}: "
                f"{difference:.6f}"
            )

    output_dir = (
        ROOT_DIR / "experiments" / "attention"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 10),
        constrained_layout=True
    )

    for i, ax in enumerate(axes.flat):

        image = ax.imshow(
            weights[0, i].cpu().numpy(),
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        ax.set_title(f"Attention Head {i + 1}")
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        ax.set_xticks(range(T))
        ax.set_yticks(range(T))

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Attention weight",
        shrink=0.8
    )

    fig.suptitle(
        "Sophos - Multi-Head Causal Attention"
    )

    filepath = (
        output_dir / "multihead_attention.png"
    )

    fig.savefig(filepath, dpi=150)

    plt.close(fig)

    print(f"\nHeatmap saved: {filepath}")

    print("\nMULTI-HEAD ATTENTION INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
