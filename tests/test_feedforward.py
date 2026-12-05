
import pytest
import torch

from src.model.feedforward import FeedForward


@pytest.fixture
def model():

    torch.manual_seed(42)

    return FeedForward(
        n_embd=64,
        dropout=0.0
    )


def test_parameter_count(model):

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 33088


def test_hidden_dimension(model):

    assert model.hidden_dim == 256


def test_output_shape(model):

    x = torch.randn(2, 8, 64)

    assert model(x).shape == x.shape


def test_token_independence(model):

    x1 = torch.randn(2, 8, 64)

    x2 = x1.clone()

    x2[:, 4:, :] += 10.0

    output1 = model(x1)
    output2 = model(x2)

    assert torch.allclose(
        output1[:, :4, :],
        output2[:, :4, :],
        atol=1e-6
    )


def test_backward_pass(model):

    x = torch.randn(
        2, 8, 64,
        requires_grad=True
    )

    model(x).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_custom_expansion_factor():

    model = FeedForward(
        n_embd=64,
        expansion_factor=2
    )

    assert model.hidden_dim == 128


def test_invalid_embedding_dimension():

    with pytest.raises(ValueError):

        FeedForward(n_embd=0)


def test_invalid_expansion_factor():

    with pytest.raises(ValueError):

        FeedForward(
            n_embd=64,
            expansion_factor=0
        )


def test_dropout_behavior():

    model = FeedForward(
        n_embd=64,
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
