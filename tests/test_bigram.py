
import pytest
import torch
import torch.nn.functional as F

from src.model.bigram import BigramLanguageModel


@pytest.fixture
def model():

    torch.manual_seed(42)

    return BigramLanguageModel(
        vocab_size=87
    )


def test_parameter_count(model):

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 7569


def test_embedding_shape(model):

    assert (
        model.token_embedding_table.weight.shape
        == (87, 87)
    )


def test_forward_shape(model):

    x = torch.randint(0, 87, (4, 32))

    logits, loss = model(x)

    assert logits.shape == (4, 32, 87)
    assert loss is None


def test_loss_shape(model):

    x = torch.randint(0, 87, (4, 32))
    y = torch.randint(0, 87, (4, 32))

    logits, loss = model(x, y)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_cross_entropy(model):

    x = torch.randint(0, 87, (2, 8))
    y = torch.randint(0, 87, (2, 8))

    logits, loss = model(x, y)

    expected = F.cross_entropy(
        logits.reshape(-1, 87),
        y.reshape(-1)
    )

    assert torch.allclose(loss, expected)


def test_probability_distribution(model):

    x = torch.randint(0, 87, (2, 8))

    logits, _ = model(x)

    probabilities = F.softmax(
        logits,
        dim=-1
    )

    sums = probabilities.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums)
    )


def test_bigram_context_independence(model):

    first = torch.tensor([[10, 20, 30]])
    second = torch.tensor([[40, 50, 30]])

    logits1, _ = model(first)
    logits2, _ = model(second)

    assert torch.equal(
        logits1[:, -1, :],
        logits2[:, -1, :]
    )


def test_backward_pass(model):

    x = torch.randint(0, 87, (4, 8))
    y = torch.randint(0, 87, (4, 8))

    _, loss = model(x, y)

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()


def test_optimizer_update(model):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01
    )

    x = torch.randint(0, 87, (4, 8))
    y = torch.randint(0, 87, (4, 8))

    before = (
        model.token_embedding_table.weight
        .detach()
        .clone()
    )

    _, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    after = (
        model.token_embedding_table.weight
        .detach()
    )

    assert not torch.equal(before, after)


def test_generation_shape(model):

    context = torch.tensor([[56, 63]])

    output = model.generate(
        context,
        max_new_tokens=20
    )

    assert output.shape == (1, 22)


def test_generation_preserves_prompt(model):

    context = torch.tensor([[56, 63, 79, 77]])

    output = model.generate(
        context,
        max_new_tokens=10
    )

    assert torch.equal(
        output[:, :4],
        context
    )


def test_generated_token_range(model):

    context = torch.tensor([[56]])

    output = model.generate(
        context,
        max_new_tokens=100
    )

    assert output.min().item() >= 0
    assert output.max().item() < 87


def test_zero_generation(model):

    context = torch.tensor([[56, 63]])

    output = model.generate(
        context,
        max_new_tokens=0
    )

    assert torch.equal(output, context)


def test_invalid_temperature(model):

    with pytest.raises(ValueError):

        model.generate(
            torch.tensor([[56]]),
            max_new_tokens=10,
            temperature=0
        )


def test_negative_generation_length(model):

    with pytest.raises(ValueError):

        model.generate(
            torch.tensor([[56]]),
            max_new_tokens=-1
        )


def test_invalid_vocabulary_size():

    with pytest.raises(ValueError):

        BigramLanguageModel(vocab_size=0)


def test_checkpoint_round_trip(model, tmp_path):

    filepath = tmp_path / "model.pt"

    torch.save(
        model.state_dict(),
        filepath
    )

    restored = BigramLanguageModel(
        vocab_size=87
    )

    restored.load_state_dict(
        torch.load(
            filepath,
            map_location="cpu",
            weights_only=True
        )
    )

    x = torch.randint(0, 87, (2, 8))

    original_logits, _ = model(x)
    restored_logits, _ = restored(x)

    assert torch.equal(
        original_logits,
        restored_logits
    )
