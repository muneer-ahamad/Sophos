
import pytest
import torch

from src.data.dataset import LanguageModelDataset


@pytest.fixture
def dataset():

    tokens = torch.arange(
        20,
        dtype=torch.long
    )

    return LanguageModelDataset(
        tokens,
        block_size=4
    )


def test_dataset_length(dataset):

    assert len(dataset) == 16


def test_first_sample(dataset):

    x, y = dataset[0]

    assert x.tolist() == [0, 1, 2, 3]
    assert y.tolist() == [1, 2, 3, 4]


def test_last_sample(dataset):

    x, y = dataset[len(dataset) - 1]

    assert x.tolist() == [15, 16, 17, 18]
    assert y.tolist() == [16, 17, 18, 19]


def test_sample_shape(dataset):

    x, y = dataset[0]

    assert x.shape == (4,)
    assert y.shape == (4,)


def test_target_alignment(dataset):

    for i in range(len(dataset)):

        x, y = dataset[i]

        assert torch.equal(
            x[1:],
            y[:-1]
        )


def test_batch_shape(dataset):

    x, y = dataset.get_batch(
        batch_size=8
    )

    assert x.shape == (8, 4)
    assert y.shape == (8, 4)


def test_batch_dtype(dataset):

    x, y = dataset.get_batch(4)

    assert x.dtype == torch.long
    assert y.dtype == torch.long


def test_batch_alignment(dataset):

    x, y = dataset.get_batch(8)

    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )


def test_reproducible_sampling(dataset):

    first = torch.Generator().manual_seed(42)

    second = torch.Generator().manual_seed(42)

    x1, y1 = dataset.get_batch(
        4,
        generator=first
    )

    x2, y2 = dataset.get_batch(
        4,
        generator=second
    )

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_invalid_index(dataset):

    with pytest.raises(IndexError):

        dataset[len(dataset)]


def test_negative_index(dataset):

    with pytest.raises(IndexError):

        dataset[-1]


def test_invalid_block_size():

    with pytest.raises(ValueError):

        LanguageModelDataset(
            torch.arange(10),
            block_size=0
        )


def test_dataset_too_short():

    with pytest.raises(ValueError):

        LanguageModelDataset(
            torch.arange(4),
            block_size=4
        )


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        LanguageModelDataset(
            torch.zeros((2, 10), dtype=torch.long),
            block_size=4
        )


def test_invalid_dtype():

    with pytest.raises(ValueError):

        LanguageModelDataset(
            torch.arange(10, dtype=torch.float32),
            block_size=4
        )


def test_invalid_batch_size(dataset):

    with pytest.raises(ValueError):

        dataset.get_batch(0)


def test_load_from_file(tmp_path):

    filepath = tmp_path / "tokens.pt"

    tokens = torch.arange(
        20,
        dtype=torch.long
    )

    torch.save(tokens, filepath)

    dataset = LanguageModelDataset.from_file(
        filepath,
        block_size=4
    )

    assert torch.equal(
        dataset.tokens,
        tokens
    )

    assert len(dataset) == 16
