
import pytest
import torch

from src.model.attention import MultiHeadAttention


@pytest.fixture
def model():

    torch.manual_seed(42)

    attention = MultiHeadAttention(
        n_embd=64,
        n_head=4,
        block_size=8,
        dropout=0.0
    )

    attention.eval()

    return attention


def test_parameter_count(model):

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 16448


def test_number_of_heads(model):

    assert len(model.heads) == 4


def test_head_size(model):

    assert model.head_size == 16


def test_output_shape(model):

    x = torch.randn(2, 8, 64)

    output = model(x)

    assert output.shape == (2, 8, 64)


def test_attention_shape(model):

    x = torch.randn(2, 8, 64)

    _, weights = model(
        x,
        return_attention=True
    )

    assert weights.shape == (2, 4, 8, 8)


def test_attention_row_sums(model):

    x = torch.randn(2, 8, 64)

    _, weights = model(
        x,
        return_attention=True
    )

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(2, 4, 8),
        atol=1e-6
    )


def test_causal_mask_all_heads(model):

    x = torch.randn(2, 8, 64)

    _, weights = model(
        x,
        return_attention=True
    )

    assert torch.count_nonzero(
        torch.triu(weights, diagonal=1)
    ).item() == 0


def test_causal_independence(model):

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 4:, :] = torch.randn(2, 4, 64)

    output1 = model(x1)
    output2 = model(x2)

    assert torch.allclose(
        output1[:, :4, :],
        output2[:, :4, :],
        atol=1e-6
    )


def test_context_dependency(model):

    x1 = torch.randn(2, 8, 64)
    x2 = x1.clone()

    x2[:, 0, :] += 5.0

    output1 = model(x1)
    output2 = model(x2)

    assert not torch.allclose(
        output1[:, -1, :],
        output2[:, -1, :]
    )


def test_independent_head_parameters(model):

    first = model.heads[0].query.weight
    second = model.heads[1].query.weight

    assert first is not second

    assert first.data_ptr() != second.data_ptr()


def test_different_attention_distributions(model):

    x = torch.randn(2, 8, 64)

    _, weights = model(
        x,
        return_attention=True
    )

    assert not torch.allclose(
        weights[:, 0],
        weights[:, 1]
    )


def test_return_attention_consistency(model):

    x = torch.randn(2, 8, 64)

    output1 = model(x)

    output2, _ = model(
        x,
        return_attention=True
    )

    assert torch.allclose(
        output1,
        output2,
        atol=1e-6
    )


def test_backward_pass(model):

    x = torch.randn(
        2, 8, 64,
        requires_grad=True
    )

    output = model(x)

    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_shorter_sequence(model):

    x = torch.randn(2, 4, 64)

    assert model(x).shape == (2, 4, 64)


def test_single_token(model):

    x = torch.randn(2, 1, 64)

    output, weights = model(
        x,
        return_attention=True
    )

    assert output.shape == (2, 1, 64)

    assert torch.allclose(
        weights,
        torch.ones(2, 4, 1, 1)
    )


def test_sequence_too_long(model):

    x = torch.randn(2, 9, 64)

    with pytest.raises(ValueError):
        model(x)


def test_invalid_head_count():

    with pytest.raises(ValueError):

        MultiHeadAttention(
            n_embd=64,
            n_head=0,
            block_size=8
        )


def test_invalid_embedding_dimension():

    with pytest.raises(ValueError):

        MultiHeadAttention(
            n_embd=63,
            n_head=4,
            block_size=8
        )


def test_checkpoint_round_trip(model, tmp_path):

    filepath = tmp_path / "attention.pt"

    torch.save(
        model.state_dict(),
        filepath
    )

    restored = MultiHeadAttention(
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
        model(x),
        restored(x),
        atol=1e-6
    )


def test_dropout_behavior():

    torch.manual_seed(42)

    model = MultiHeadAttention(
        n_embd=64,
        n_head=4,
        block_size=8,
        dropout=0.5
    )

    x = torch.randn(2, 8, 64)

    model.train()

    output1 = model(x)
    output2 = model(x)

    assert not torch.allclose(
        output1,
        output2
    )

    model.eval()

    output3 = model(x)
    output4 = model(x)

    assert torch.allclose(
        output3,
        output4
    )
