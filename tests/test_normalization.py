
import pytest

from src.data.normalization import (
    normalize_unicode,
    normalize_line_endings,
    remove_invisible_characters,
    normalize_whitespace,
    normalize_text
)


def test_unicode_composition():

    assert normalize_unicode("e\u0301") == "é"


def test_greek_unicode_preserved():

    text = "Ἀριστοτέλης"

    assert normalize_text(text) == text


def test_windows_line_endings():

    assert normalize_line_endings(
        "Zeus\r\nAthena"
    ) == "Zeus\nAthena"


def test_old_mac_line_endings():

    assert normalize_line_endings(
        "Zeus\rAthena"
    ) == "Zeus\nAthena"


@pytest.mark.parametrize(
    "character",
    [
        "\ufeff",
        "\u200b",
        "\u2060",
        "\u00ad",
        "\x00",
        "\x07"
    ]
)
def test_invisible_character_removal(character):

    text = f"Ze{character}us"

    assert remove_invisible_characters(text) == "Zeus"


def test_newlines_preserved():

    text = "Zeus\nAthena"

    assert normalize_text(text) == text


def test_nonbreaking_space():

    assert normalize_text(
        "Zeus\u00a0was"
    ) == "Zeus was"


def test_narrow_nonbreaking_space():

    assert normalize_text(
        "Zeus\u202fwas"
    ) == "Zeus was"


def test_tabs():

    assert normalize_whitespace(
        "\tZeus"
    ) == "    Zeus"


def test_trailing_whitespace():

    assert normalize_text(
        "Zeus   \nAthena   "
    ) == "Zeus\nAthena"


def test_excessive_blank_lines():

    assert normalize_text(
        "Zeus\n\n\n\nAthena"
    ) == "Zeus\n\nAthena"


def test_paragraph_preservation():

    text = "First paragraph.\n\nSecond paragraph."

    assert normalize_text(text) == text


def test_poetry_preservation():

    text = (
        "Sing, O goddess,\n"
        "    the anger of Achilles,\n"
        "Son of Peleus."
    )

    assert normalize_text(text) == text


def test_punctuation_preservation():

    text = "“Justice,” said Socrates—“what is it?”"

    assert normalize_text(text) == text


def test_capitalization_preservation():

    text = "ZEUS Athena Socrates"

    assert normalize_text(text) == text


def test_multiple_spaces_preserved():

    assert normalize_text(
        "Zeus    Athena"
    ) == "Zeus    Athena"


def test_document_boundaries():

    assert normalize_text(
        "\n\nZeus\n\n"
    ) == "Zeus"


def test_empty_string():

    assert normalize_text("") == ""


def test_invalid_input():

    with pytest.raises(TypeError):

        normalize_text(None)


@pytest.mark.parametrize(
    "text",
    [
        "Zeus\r\n\r\n\r\nAthena   ",
        "\ufeffSocrates\u00a0said",
        "e\u0301\n\n\n\nJustice",
        "“Wisdom”—Plato",
        "\tAchilles\u200b",
        ""
    ]
)
def test_idempotency(text):

    normalized = normalize_text(text)

    assert normalize_text(normalized) == normalized
