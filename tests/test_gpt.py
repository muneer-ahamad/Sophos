
import pytest
import torch
import torch.nn.functional as F

from src.model.gpt import SophosGPT


@pytest.fixture
def model():

    torch.manual_seed(42)

    model = SophosGPT(
        vocab_size=87,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.0
    )

    model.eval()

    return model


def test_full_parameter_count():

    model = SophosGPT(vocab_size=87)

    assert model.count_parameters() == 213056


def test_weight_tying(model):

    assert (
        model.lm_head.weight
        is model.token_embedding_table.weight
    )


def test_untied_weights():

    model = SophosGPT(
        vocab_size=87,
        weight_tying=False
    )

    assert (
        model.lm_head.weight
        is not model.token_embedding_table.weight
    )

    assert model.count_parameters() == 218624


def test_forward_shape(model):

    x = torch.randint(0, 87, (2, 16))

    logits, loss = model(x)

    assert logits.shape == (2, 16, 87)

    assert loss is None


def test_loss_computation(model):

    x = torch.randint(0, 87, (2, 16))
    y = torch.randint(0, 87, (2, 16))

    logits, loss = model(x, y)

    expected = F.cross_entropy(
        logits.reshape(-1, 87),
        y.reshape(-1)
    )

    assert loss.ndim == 0

    assert torch.allclose(loss, expected)


def test_finite_logits(model):

    x = torch.randint(0, 87, (2, 16))

    logits, _ = model(x)

    assert torch.isfinite(logits).all()


def test_probability_distribution(model):

    x = torch.randint(0, 87, (2, 16))

    logits, _ = model(x)

    probabilities = F.softmax(logits, dim=-1)

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(2, 16),
        atol=1e-6
    )


def test_attention_maps(model):

    x = torch.randint(0, 87, (2, 16))

    _, _, maps = model(
        x,
        return_attention=True
    )

    assert len(maps) == 2

    for weights in maps:

        assert weights.shape == (2, 4, 16, 16)

        assert torch.count_nonzero(
            torch.triu(weights, diagonal=1)
        ).item() == 0


def test_return_attention_consistency(model):

    x = torch.randint(0, 87, (2, 16))

    logits1, _ = model(x)

    logits2, _, _ = model(
        x,
        return_attention=True
    )

    assert torch.allclose(
        logits1,
        logits2,
        atol=1e-6
    )


def test_causal_independence(model):

    x1 = torch.randint(0, 87, (2, 16))

    x2 = x1.clone()

    x2[:, 8:] = (x2[:, 8:] + 1) % 87

    logits1, _ = model(x1)
    logits2, _ = model(x2)

    assert torch.allclose(
        logits1[:, :8],
        logits2[:, :8],
        atol=1e-6
    )


def test_context_dependency(model):

    x1 = torch.randint(0, 87, (2, 16))

    x2 = x1.clone()

    x2[:, 0] = (x2[:, 0] + 1) % 87

    logits1, _ = model(x1)
    logits2, _ = model(x2)

    assert not torch.allclose(
        logits1[:, -1],
        logits2[:, -1]
    )


def test_positional_information(model):

    x = torch.full(
        (1, 8),
        10,
        dtype=torch.long
    )

    logits, _ = model(x)

    assert not torch.allclose(
        logits[:, 0],
        logits[:, 1]
    )


def test_backward_pass(model):

    x = torch.randint(0, 87, (2, 16))
    y = torch.randint(0, 87, (2, 16))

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
        lr=1e-3
    )

    before = (
        model.token_embedding_table.weight
        .detach()
        .clone()
    )

    x = torch.randint(0, 87, (2, 16))
    y = torch.randint(0, 87, (2, 16))

    optimizer.zero_grad()

    _, loss = model(x, y)

    loss.backward()

    optimizer.step()

    assert not torch.equal(
        before,
        model.token_embedding_table.weight
    )


def test_short_sequence(model):

    x = torch.randint(0, 87, (2, 4))

    logits, _ = model(x)

    assert logits.shape == (2, 4, 87)


def test_single_token(model):

    x = torch.randint(0, 87, (2, 1))

    logits, _ = model(x)

    assert logits.shape == (2, 1, 87)


def test_sequence_too_long(model):

    x = torch.randint(0, 87, (2, 17))

    with pytest.raises(ValueError):

        model(x)


def test_invalid_target_shape(model):

    x = torch.randint(0, 87, (2, 16))
    y = torch.randint(0, 87, (2, 8))

    with pytest.raises(ValueError):

        model(x, y)


def test_generation_shape(model):

    prompt = torch.tensor([[56, 63, 79, 77]])

    output = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert output.shape == (1, 14)


def test_generation_preserves_prompt(model):

    prompt = torch.tensor([[56, 63, 79, 77]])

    output = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert torch.equal(
        output[:, :4],
        prompt
    )


def test_generation_context_cropping(model):

    prompt = torch.randint(0, 87, (1, 16))

    output = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert output.shape == (1, 26)


def test_generation_blocked_tokens(model):

    prompt = torch.tensor([[56, 63, 79, 77]])

    output = model.generate(

        prompt,
        max_new_tokens=20,
        blocked_token_ids=[0, 1, 2, 3]

    )

    assert (output[:, 4:] >= 4).all()


def test_top_k_one(model):

    prompt = torch.tensor([[56, 63, 79, 77]])

    logits, _ = model(prompt)

    expected = logits[:, -1].argmax(dim=-1)

    output = model.generate(
        prompt,
        max_new_tokens=1,
        top_k=1
    )

    assert torch.equal(
        output[:, -1],
        expected
    )


def test_zero_generation(model):

    prompt = torch.tensor([[56, 63, 79, 77]])

    output = model.generate(
        prompt,
        max_new_tokens=0
    )

    assert torch.equal(output, prompt)


def test_invalid_temperature(model):

    with pytest.raises(ValueError):

        model.generate(
            torch.tensor([[56]]),
            max_new_tokens=1,
            temperature=0
        )


def test_empty_prompt(model):

    with pytest.raises(ValueError):

        model.generate(
            torch.empty(1, 0, dtype=torch.long),
            max_new_tokens=1
        )


def test_invalid_configuration():

    with pytest.raises(ValueError):

        SophosGPT(
            vocab_size=87,
            n_embd=64,
            n_head=3
        )


def test_generation_restores_training_mode(model):

    model.train()

    model.generate(
        torch.tensor([[56]]),
        max_new_tokens=1
    )

    assert model.training


def test_checkpoint_round_trip(model, tmp_path):

    path = tmp_path / "gpt.pt"

    torch.save(model.state_dict(), path)

    restored = SophosGPT(
        vocab_size=87,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.0
    )

    restored.load_state_dict(

        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    )

    restored.eval()

    x = torch.randint(0, 87, (2, 16))

    logits1, _ = model(x)
    logits2, _ = restored(x)

    assert torch.allclose(
        logits1,
        logits2,
        atol=1e-6
    )


def test_dropout_behavior():

    model = SophosGPT(
        vocab_size=87,
        block_size=16,
        n_embd=32,
        n_head=4,
        n_layer=2,
        dropout=0.5
    )

    x = torch.randint(0, 87, (2, 16))

    model.train()

    logits1, _ = model(x)
    logits2, _ = model(x)

    assert not torch.allclose(
        logits1,
        logits2
    )

    model.eval()

    logits1, _ = model(x)
    logits2, _ = model(x)

    assert torch.allclose(
        logits1,
        logits2
    )
