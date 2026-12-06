
import json

import pytest

from src.tokenizer.bpe_tokenizer import BPETokenizer


@pytest.fixture
def training_text():

    return (
        "Zeus ruled Olympus. "
        "Achilles fought Hector. "
        "Socrates discussed justice. "
    ) * 100


@pytest.fixture
def tokenizer(training_text):

    tokenizer = BPETokenizer()

    tokenizer.train(
        training_text,
        vocab_size=300,
        min_frequency=2,
        verbose=False
    )

    return tokenizer


# --------------------------------------------------
# Vocabulary tests
# --------------------------------------------------

def test_base_vocabulary():

    tokenizer = BPETokenizer()

    assert tokenizer.vocab_size == 260


def test_special_token_ids(tokenizer):

    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.bos_id == 2
    assert tokenizer.eos_id == 3


def test_all_byte_values_present(tokenizer):

    for byte in range(256):

        assert tokenizer.vocab[byte + 4] == bytes([byte])


def test_contiguous_vocabulary(tokenizer):

    assert sorted(tokenizer.vocab) == list(
        range(tokenizer.vocab_size)
    )


def test_target_vocabulary_size(tokenizer):

    assert tokenizer.vocab_size == 300


def test_merge_count(tokenizer):

    assert len(tokenizer.merges) == (
        tokenizer.vocab_size - 260
    )


def test_merge_dependencies(tokenizer):

    for (left, right), new_id in tokenizer.merges.items():

        assert left < new_id
        assert right < new_id

        assert tokenizer.vocab[new_id] == (
            tokenizer.vocab[left]
            + tokenizer.vocab[right]
        )


# --------------------------------------------------
# BPE algorithm tests
# --------------------------------------------------

def test_weighted_pair_counting():

    frequencies = {
        (10, 11, 12): 5,
        (10, 11, 13): 3
    }

    counts = BPETokenizer.get_pair_counts(
        frequencies
    )

    assert counts[(10, 11)] == 8
    assert counts[(11, 12)] == 5
    assert counts[(11, 13)] == 3


def test_repeated_pair_counting():

    counts = BPETokenizer.get_pair_counts({
        (10, 10, 10): 2
    })

    assert counts[(10, 10)] == 4


def test_merge_sequence():

    result = BPETokenizer.merge_sequence(
        (10, 11, 12, 10, 11),
        (10, 11),
        260
    )

    assert result == (260, 12, 260)


def test_non_overlapping_merges():

    result = BPETokenizer.merge_sequence(
        (10, 10, 10),
        (10, 10),
        260
    )

    assert result == (260, 10)


def test_merge_absent_pair():

    sequence = (10, 11, 12)

    result = BPETokenizer.merge_sequence(
        sequence,
        (20, 21),
        260
    )

    assert result == sequence


def test_first_merge():

    tokenizer = BPETokenizer()

    tokenizer.train(
        "ababab",
        vocab_size=261,
        verbose=False
    )

    pair = (
        ord("a") + 4,
        ord("b") + 4
    )

    assert tokenizer.merges[pair] == 260

    assert tokenizer.encode("ababab") == [
        260, 260, 260
    ]


def test_minimum_frequency():

    tokenizer = BPETokenizer()

    tokenizer.train(
        "abc",
        vocab_size=300,
        min_frequency=2,
        verbose=False
    )

    assert tokenizer.vocab_size == 260


def test_deterministic_training(training_text):

    first = BPETokenizer()
    second = BPETokenizer()

    for tokenizer in [first, second]:

        tokenizer.train(
            training_text,
            vocab_size=300,
            verbose=False
        )

    assert first.merges == second.merges
    assert first.vocab == second.vocab


# --------------------------------------------------
# Encoding and decoding tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Zeus ruled Olympus.",
        "Socrates discussed justice.",
        "I love artificial intelligence.",
        "Ἀριστοτέλης",
        "“Know thyself” — Socrates.",
        "Ancient Greece 🏛️",
        "你好世界",
        "नमस्ते",
        "  spaces   and\n\nnewlines\t",
        "",
        "<BOS><EOS>",
        "abc_123"
    ]
)
def test_lossless_roundtrip(tokenizer, text):

    ids = tokenizer.encode(text)

    decoded = tokenizer.decode(
        ids,
        errors="strict"
    )

    assert decoded == text


def test_no_unknown_tokens(tokenizer):

    ids = tokenizer.encode(
        "Unseen Unicode: Ω 世界 🏛️"
    )

    assert tokenizer.unk_id not in ids


def test_pretokenization_preserves_text():

    text = "  Zeus_123!\nΩ\t你好 🏛️"

    pieces = BPETokenizer.pretokenize(text)

    assert "".join(pieces) == text


def test_all_encoded_ids_valid(tokenizer):

    ids = tokenizer.encode(
        "Achilles fought Hector."
    )

    assert all(
        0 <= token_id < tokenizer.vocab_size
        for token_id in ids
    )


def test_bos_eos(tokenizer):

    ids = tokenizer.encode(
        "Zeus",
        add_bos=True,
        add_eos=True
    )

    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id

    assert tokenizer.decode(ids) == "Zeus"


def test_preserve_special_tokens(tokenizer):

    ids = tokenizer.encode(
        "Zeus",
        add_bos=True,
        add_eos=True
    )

    assert tokenizer.decode(
        ids,
        skip_special_tokens=False
    ) == "<BOS>Zeus<EOS>"


def test_padding_skipped(tokenizer):

    ids = tokenizer.encode("Zeus")

    ids.extend([tokenizer.pad_id] * 3)

    assert tokenizer.decode(ids) == "Zeus"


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


def test_compression(tokenizer):

    text = "Zeus ruled Olympus."

    assert len(tokenizer.encode(text)) < len(text)


# --------------------------------------------------
# Serialization tests
# --------------------------------------------------

def test_serialization(tokenizer, tmp_path):

    filepath = tmp_path / "tokenizer.json"

    tokenizer.save(filepath)

    restored = BPETokenizer.load(filepath)

    assert restored.vocab == tokenizer.vocab
    assert restored.merges == tokenizer.merges

    text = "Zeus ruled Olympus. Ω"

    assert restored.encode(text) == tokenizer.encode(text)

    assert restored.decode(
        restored.encode(text)
    ) == text


def test_invalid_tokenizer_type(tokenizer, tmp_path):

    filepath = tmp_path / "tokenizer.json"

    tokenizer.save(filepath)

    data = json.loads(
        filepath.read_text(encoding="utf-8")
    )

    data["tokenizer_type"] = "invalid"

    filepath.write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        BPETokenizer.load(filepath)


def test_invalid_merge_id(tokenizer, tmp_path):

    filepath = tmp_path / "tokenizer.json"

    tokenizer.save(filepath)

    data = json.loads(
        filepath.read_text(encoding="utf-8")
    )

    data["merges"][0][2] = 999

    filepath.write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        BPETokenizer.load(filepath)


# --------------------------------------------------
# Error handling and retraining tests
# --------------------------------------------------

def test_empty_training_text():

    with pytest.raises(ValueError):

        BPETokenizer().train("")


def test_invalid_vocabulary_size():

    with pytest.raises(ValueError):

        BPETokenizer().train(
            "Zeus",
            vocab_size=100
        )


def test_invalid_minimum_frequency():

    with pytest.raises(ValueError):

        BPETokenizer().train(
            "Zeus",
            min_frequency=0
        )


def test_untrained_encoding():

    with pytest.raises(RuntimeError):

        BPETokenizer().encode("Zeus")


def test_untrained_decoding():

    with pytest.raises(RuntimeError):

        BPETokenizer().decode([10])


def test_retraining_clears_cache():

    tokenizer = BPETokenizer()

    tokenizer.train(
        "ababab",
        vocab_size=261,
        verbose=False
    )

    assert tokenizer.encode("ab") == [260]

    tokenizer.train(
        "cdcdcd",
        vocab_size=261,
        verbose=False
    )

    assert tokenizer.encode("ab") == [
        ord("a") + 4,
        ord("b") + 4
    ]
