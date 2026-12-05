
import pytest

from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


@pytest.fixture
def tokenizer():

    tokenizer = CharacterTokenizer()

    tokenizer.train("Zeus ruled Olympus.")

    return tokenizer


def test_vocabulary_size(tokenizer):

    expected_size = (
        len(set("Zeus ruled Olympus.")) + 4
    )

    assert tokenizer.vocab_size == expected_size


def test_special_token_ids(tokenizer):

    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.bos_id == 2
    assert tokenizer.eos_id == 3


def test_deterministic_vocabulary():

    first = CharacterTokenizer()
    second = CharacterTokenizer()

    first.train("abcabc")
    second.train("cbacba")

    assert first.stoi == second.stoi
    assert first.itos == second.itos


def test_encoding(tokenizer):

    encoded = tokenizer.encode("Zeus")

    expected = [
        tokenizer.stoi["Z"],
        tokenizer.stoi["e"],
        tokenizer.stoi["u"],
        tokenizer.stoi["s"]
    ]

    assert encoded == expected


def test_decoding(tokenizer):

    token_ids = [
        tokenizer.stoi["Z"],
        tokenizer.stoi["e"],
        tokenizer.stoi["u"],
        tokenizer.stoi["s"]
    ]

    assert tokenizer.decode(token_ids) == "Zeus"


@pytest.mark.parametrize(
    "text",
    [
        "Zeus",
        "Olympus",
        "Zeus ruled Olympus.",
        " ",
        ""
    ]
)
def test_round_trip(tokenizer, text):

    encoded = tokenizer.encode(text)

    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_unknown_character(tokenizer):

    encoded = tokenizer.encode("Ω")

    assert encoded == [tokenizer.unk_id]


def test_unknown_character_decoding(tokenizer):

    decoded = tokenizer.decode(
        [tokenizer.unk_id]
    )

    assert decoded == "\ufffd"


def test_bos_token(tokenizer):

    encoded = tokenizer.encode(
        "Zeus",
        add_bos=True
    )

    assert encoded[0] == tokenizer.bos_id

    assert len(encoded) == 5


def test_eos_token(tokenizer):

    encoded = tokenizer.encode(
        "Zeus",
        add_eos=True
    )

    assert encoded[-1] == tokenizer.eos_id

    assert len(encoded) == 5


def test_bos_and_eos(tokenizer):

    encoded = tokenizer.encode(
        "Zeus",
        add_bos=True,
        add_eos=True
    )

    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id

    assert len(encoded) == 6

    assert tokenizer.decode(encoded) == "Zeus"


def test_preserve_special_tokens(tokenizer):

    encoded = tokenizer.encode(
        "Zeus",
        add_bos=True,
        add_eos=True
    )

    decoded = tokenizer.decode(
        encoded,
        skip_special_tokens=False
    )

    assert decoded == "<BOS>Zeus<EOS>"


def test_padding_decoding(tokenizer):

    encoded = [
        tokenizer.pad_id,
        tokenizer.stoi["Z"],
        tokenizer.pad_id
    ]

    assert tokenizer.decode(encoded) == "Z"


def test_empty_encoding(tokenizer):

    assert tokenizer.encode("") == []


def test_empty_decoding(tokenizer):

    assert tokenizer.decode([]) == ""


def test_invalid_token_id(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.decode([999999])


def test_negative_token_id(tokenizer):

    with pytest.raises(ValueError):

        tokenizer.decode([-1])


def test_empty_training_text():

    tokenizer = CharacterTokenizer()

    with pytest.raises(ValueError):

        tokenizer.train("")


def test_untrained_encoding():

    tokenizer = CharacterTokenizer()

    with pytest.raises(RuntimeError):

        tokenizer.encode("Zeus")


def test_untrained_decoding():

    tokenizer = CharacterTokenizer()

    with pytest.raises(RuntimeError):

        tokenizer.decode([1, 2, 3])


def test_serialization(tokenizer, tmp_path):

    filepath = tmp_path / "tokenizer.json"

    tokenizer.save(filepath)

    assert filepath.exists()

    restored = CharacterTokenizer.load(filepath)

    assert restored.stoi == tokenizer.stoi
    assert restored.itos == tokenizer.itos

    assert (
        restored.vocab_size
        == tokenizer.vocab_size
    )

    sample = "Zeus ruled Olympus."

    assert (
        restored.encode(sample)
        == tokenizer.encode(sample)
    )

    assert (
        restored.decode(restored.encode(sample))
        == sample
    )


def test_vocabulary_consistency(tokenizer):

    for token, token_id in tokenizer.stoi.items():

        assert tokenizer.itos[token_id] == token


def test_contiguous_token_ids(tokenizer):

    actual_ids = sorted(tokenizer.itos.keys())

    expected_ids = list(
        range(tokenizer.vocab_size)
    )

    assert actual_ids == expected_ids
