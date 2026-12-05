
import pytest
import torch

from src.model.attention import AttentionHead


@pytest.fixture
def head():

    torch.manual_seed(42)

    model = AttentionHead(
        n_embd=32,
        head_size=16,
        block_size=8,
        dropout=0.0
    )

    model.eval()

    return model


def test_parameter_count(head):

    count = sum(
        p.numel()
        for p in head.parameters()
        if p.requires_grad
    )

    assert count == 1536


def test_output_shape(head):

    x = torch.randn(2, 8, 32)

    output = head(x)

    assert output.shape == (2, 8, 16)


def test_attention_shape(head):

    x = torch.randn(2, 8, 32)

    _, weights = head(
        x,
        return_attention=True
    )

    assert weights.shape == (2, 8, 8)


def test_attention_row_sums(head):

    x = torch.randn(2, 8, 32)

    _, weights = head(
        x,
        return_attention=True
    )

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(2, 8),
        atol=1e-6
    )


def test_nonnegative_weights(head):

    x = torch.randn(2, 8, 32)

    _, weights = head(
        x,
        return_attention=True
    )

    assert (weights >= 0).all()


def test_causal_mask(head):

    x = torch.randn(2, 8, 32)

    _, weights = head(
        x,
        return_attention=True
    )

    future_weights = torch.triu(
        weights,
        diagonal=1
    )

    assert torch.count_nonzero(
        future_weights
    ).item() == 0


def test_causal_independence(head):

    x1 = torch.randn(2, 8, 32)

    x2 = x1.clone()

    # Modify only future positions.

    x2[:, 4:, :] = torch.randn(2, 4, 32)

    output1 = head(x1)
    output2 = head(x2)

    # Earlier outputs must not change.

    assert torch.allclose(
        output1[:, :4, :],
        output2[:, :4, :],
        atol=1e-6
    )


def test_context_dependency(head):

    x1 = torch.randn(2, 8, 32)

    x2 = x1.clone()

    # Modify a preceding token.

    x2[:, 0, :] += 5.0

    output1 = head(x1)
    output2 = head(x2)

    # Later outputs should be influenced.

    assert not torch.allclose(
        output1[:, -1, :],
        output2[:, -1, :]
    )


def test_single_token(head):

    x = torch.randn(2, 1, 32)

    output, weights = head(
        x,
        return_attention=True
    )

    assert output.shape == (2, 1, 16)

    assert torch.allclose(
        weights,
        torch.ones(2, 1, 1)
    )

    assert torch.allclose(
        output,
        head.value(x),
        atol=1e-6
    )


def test_shorter_sequence(head):

    x = torch.randn(2, 4, 32)

    output = head(x)

    assert output.shape == (2, 4, 16)


def test_sequence_too_long(head):

    x = torch.randn(2, 9, 32)

    with pytest.raises(ValueError):

        head(x)


def test_backward_pass(head):

    x = torch.randn(
        2, 8, 32,
        requires_grad=True
    )

    output = head(x)

    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None

    assert torch.isfinite(x.grad).all()

    for parameter in head.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_mask_is_buffer(head):

    buffers = dict(
        head.named_buffers()
    )

    parameters = dict(
        head.named_parameters()
    )

    assert "tril" in buffers

    assert "tril" not in parameters
