
import pytest
import torch
import torch.nn as nn

from src.model.block import TransformerBlock


@pytest.fixture
def block():

    torch.manual_seed(42)

    model = TransformerBlock(
        n_embd=64,
        n_head=4,
        block_size=8,
        dropout=0.0
    )

    model.eval()

    return model


def test_parameter_count(block):

    count = sum(
        p.numel()
        for p in block.parameters()
        if p.requires_grad
    )

    assert count == 49792


def test_output_shape(block):

    x = torch.randn(2, 8, 64)

    assert block(x).shape == x.shape


def test_attention_shape(block):

    x = torch.randn(2, 8, 64)

    _, weights = block(
        x,
        return_attention=True
    )

    assert weights.shape == (2, 4, 8, 8)


def test_finite_output(block):

    x = torch.randn(2, 8, 64)

    assert torch.isfinite(block(x)).all()


def test_causal_independence(block):

    x1 = torch.randn(2, 8, 64)

    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    output1 = block(x1)
    output2 = block(x2)

    assert torch.allclose(
        output1[:, :4, :],
        output2[:, :4, :],
        atol=1e-6
    )


def test_context_dependency(block):

    x1 = torch.randn(2, 8, 64)

    x2 = x1.clone()

    # Change the first token's features,
    # rather than adding a constant that
    # layer normalization would remove.

    x2[:, 0, :] = torch.randn(2, 64)

    output1 = block(x1)
    output2 = block(x2)

    assert not torch.allclose(
        output1[:, -1, :],
        output2[:, -1, :]
    )


def test_residual_identity(block):

    # Zero every trainable parameter.

    with torch.no_grad():

        for parameter in block.parameters():

            parameter.zero_()

    x = torch.randn(2, 8, 64)

    output = block(x)

    # With zero transformations, only
    # the residual paths should remain.

    assert torch.allclose(
        output,
        x,
        atol=1e-6
    )


def test_layernorm_statistics(block):

    x = torch.randn(2, 8, 64) * 5 + 10

    normalized = block.ln1(x)

    mean = normalized.mean(dim=-1)

    variance = normalized.var(
        dim=-1,
        unbiased=False
    )

    assert torch.allclose(
        mean,
        torch.zeros_like(mean),
        atol=1e-6
    )

    assert torch.allclose(
        variance,
        torch.ones_like(variance),
        atol=1e-5
    )


def test_return_attention_consistency(block):

    x = torch.randn(2, 8, 64)

    output1 = block(x)

    output2, _ = block(
        x,
        return_attention=True
    )

    assert torch.allclose(
        output1,
        output2,
        atol=1e-6
    )


def test_backward_pass(block):

    x = torch.randn(
        2, 8, 64,
        requires_grad=True
    )

    block(x).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in block.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_shorter_sequence(block):

    x = torch.randn(2, 4, 64)

    assert block(x).shape == x.shape


def test_single_token(block):

    x = torch.randn(2, 1, 64)

    assert block(x).shape == x.shape


def test_sequence_too_long(block):

    x = torch.randn(2, 9, 64)

    with pytest.raises(ValueError):

        block(x)


def test_stacked_blocks():

    model = nn.Sequential(*[

        TransformerBlock(
            n_embd=64,
            n_head=4,
            block_size=8,
            dropout=0.0
        )

        for _ in range(4)

    ])

    x = torch.randn(2, 8, 64)

    assert model(x).shape == x.shape

    count = sum(
        p.numel()
        for p in model.parameters()
    )

    assert count == 199168


def test_stacked_gradient_propagation():

    model = nn.Sequential(*[

        TransformerBlock(
            n_embd=64,
            n_head=4,
            block_size=8,
            dropout=0.0
        )

        for _ in range(4)

    ])

    x = torch.randn(
        2, 8, 64,
        requires_grad=True
    )

    model(x).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for layer in model:

        for parameter in layer.parameters():

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()


def test_stacked_causality():

    model = nn.Sequential(*[

        TransformerBlock(
            n_embd=64,
            n_head=4,
            block_size=8,
            dropout=0.0
        )

        for _ in range(4)

    ])

    model.eval()

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    assert torch.allclose(
        model(x1)[:, :4, :],
        model(x2)[:, :4, :],
        atol=1e-6
    )


def test_checkpoint_round_trip(block, tmp_path):

    filepath = tmp_path / "block.pt"

    torch.save(
        block.state_dict(),
        filepath
    )

    restored = TransformerBlock(
        n_embd=64,
        n_head=4,
        block_size=8,
        dropout=0.0
    )

    restored.load_state_dict(

        torch.load(
            filepath,
            map_location="cpu",
            weights_only=True
        )

    )

    restored.eval()

    x = torch.randn(2, 8, 64)

    assert torch.allclose(
        block(x),
        restored(x),
        atol=1e-6
    )


def test_dropout_behavior():

    model = TransformerBlock(
        n_embd=64,
        n_head=4,
        block_size=8,
        dropout=0.5
    )

    x = torch.randn(2, 8, 64)

    model.train()

    assert not torch.allclose(
        model(x),
        model(x)
    )

    model.eval()

    assert torch.allclose(
        model(x),
        model(x)
    )
