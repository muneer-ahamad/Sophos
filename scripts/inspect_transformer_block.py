
import sys
from pathlib import Path

import torch
import torch.nn as nn


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.model.block import TransformerBlock


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def main():

    torch.manual_seed(42)

    B = 2
    T = 8
    C = 64
    N_HEAD = 4

    x = torch.randn(B, T, C)

    block = TransformerBlock(
        n_embd=C,
        n_head=N_HEAD,
        block_size=T,
        dropout=0.0
    )

    block.eval()

    with torch.no_grad():

        output, weights = block(
            x,
            return_attention=True
        )

    print("=" * 60)
    print("SOPHOS - TRANSFORMER BLOCK INSPECTION")
    print("=" * 60)

    print(f"Batch size: {B}")
    print(f"Sequence length: {T}")
    print(f"Embedding dimension: {C}")
    print(f"Attention heads: {N_HEAD}")

    print("\nPARAMETER BREAKDOWN")
    print("-" * 40)

    print(
        f"Attention: "
        f"{count_parameters(block.attention):,}"
    )

    print(
        f"Feed-forward: "
        f"{count_parameters(block.feedforward):,}"
    )

    print(
        f"Layer normalization 1: "
        f"{count_parameters(block.ln1):,}"
    )

    print(
        f"Layer normalization 2: "
        f"{count_parameters(block.ln2):,}"
    )

    print(
        f"Total: {count_parameters(block):,}"
    )

    print("\nTENSOR SHAPES")
    print("-" * 40)

    print(f"Input: {x.shape}")
    print(f"Output: {output.shape}")
    print(f"Attention weights: {weights.shape}")

    assert output.shape == x.shape

    assert weights.shape == (
        B, N_HEAD, T, T
    )

    assert torch.isfinite(output).all()

    print("\n[OK] Output dimensions verified")
    print("[OK] Attention dimensions verified")
    print("[OK] All output values are finite")


    # Verify causality

    modified_x = x.clone()

    modified_x[:, 4:, :] += 10.0

    with torch.no_grad():

        modified_output = block(modified_x)

    assert torch.allclose(
        output[:, :4, :],
        modified_output[:, :4, :],
        atol=1e-6
    )

    print("[OK] Transformer block preserves causality")


    # Stack multiple independent blocks

    n_layer = 4

    stacked_blocks = nn.Sequential(*[

        TransformerBlock(
            n_embd=C,
            n_head=N_HEAD,
            block_size=T,
            dropout=0.0
        )

        for _ in range(n_layer)

    ])

    stacked_blocks.eval()

    with torch.no_grad():

        stacked_output = stacked_blocks(x)

    print("\nSTACKED TRANSFORMER EXPERIMENT")
    print("-" * 40)

    print(f"Number of blocks: {n_layer}")

    print(
        f"Total parameters: "
        f"{count_parameters(stacked_blocks):,}"
    )

    print(f"Input shape: {x.shape}")

    print(
        f"Output shape: "
        f"{stacked_output.shape}"
    )

    assert stacked_output.shape == x.shape

    print("[OK] Multiple blocks stacked successfully")


    # Verify gradient propagation

    stacked_blocks.train()

    x_grad = x.clone().requires_grad_(True)

    prediction = stacked_blocks(x_grad)

    loss = prediction.square().mean()

    loss.backward()

    assert x_grad.grad is not None

    assert torch.isfinite(x_grad.grad).all()

    for parameter in stacked_blocks.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    print("\nGRADIENT INSPECTION")
    print("-" * 40)

    for i, layer in enumerate(stacked_blocks):

        grad_norm = torch.sqrt(sum(

            p.grad.square().sum()

            for p in layer.parameters()

            if p.grad is not None

        )).item()

        print(
            f"Block {i + 1} gradient norm: "
            f"{grad_norm:.6f}"
        )

    print("[OK] Gradients propagate through all blocks")

    print("\nTRANSFORMER BLOCK INSPECTION COMPLETED")


if __name__ == "__main__":
    main()
