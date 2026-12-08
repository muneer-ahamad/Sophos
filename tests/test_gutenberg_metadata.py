
import pytest

from src.data.gutenberg_metadata import (
    normalize_metadata,
    extract_gutenberg_metadata,
    compare_field
)


SAMPLE = """
The Project Gutenberg eBook of Example

Title: Example Work
Author: Example Author
Translator: Example Translator
Release date: January 1, 2000 [eBook #123]
Language: English

*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***

Author: This is literary content.
"""


def test_extract_title():
    result = extract_gutenberg_metadata(SAMPLE)
    assert result["title"] == "Example Work"


def test_extract_author():
    result = extract_gutenberg_metadata(SAMPLE)
    assert result["author"] == "Example Author"


def test_extract_translator():
    result = extract_gutenberg_metadata(SAMPLE)
    assert result["translator"] == "Example Translator"


def test_extract_language():
    result = extract_gutenberg_metadata(SAMPLE)
    assert result["language"] == "English"


def test_extract_ebook_id():
    result = extract_gutenberg_metadata(SAMPLE)
    assert result["gutenberg_ids"] == [123]


def test_extract_release_date():
    result = extract_gutenberg_metadata(SAMPLE)
    assert "2000" in result["release_date"]


def test_release_not_publication():
    result = extract_gutenberg_metadata(SAMPLE)
    assert "original_publication" not in result


def test_missing_start_marker():
    with pytest.raises(ValueError):
        extract_gutenberg_metadata("Plain text")


def test_invalid_input():
    with pytest.raises(TypeError):
        extract_gutenberg_metadata(None)


def test_normalize_case():
    assert normalize_metadata("PLATO") == "plato"


def test_normalize_punctuation():
    assert normalize_metadata("B. Jowett") == "b jowett"


def test_normalize_whitespace():
    assert normalize_metadata("  Homer  ") == "homer"


def test_compare_match():
    assert compare_field("Plato", "PLATO") == "match"


def test_compare_mismatch():
    assert (
        compare_field("Homer", "Plato")
        == "review_required"
    )


def test_compare_candidate():
    assert (
        compare_field(None, "Benjamin Jowett")
        == "candidate_available"
    )


def test_compare_missing_header():
    assert (
        compare_field("Homer", None)
        == "missing_in_header"
    )


def test_compare_missing_both():
    assert (
        compare_field(None, None)
        == "missing_both"
    )


def test_multiline_title():
    text = (
        "Title: The History\n"
        "    of Herodotus\n\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK ***"
    )

    result = extract_gutenberg_metadata(text)

    assert result["title"] == "The History of Herodotus"


def test_multiple_authors():
    text = (
        "Author: Homer\n"
        "Author: Hesiod\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK ***"
    )

    result = extract_gutenberg_metadata(text)

    assert result["author"] == "Homer; Hesiod"


def test_missing_ebook_id():
    text = (
        "Title: Example\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK ***"
    )

    result = extract_gutenberg_metadata(text)

    assert result["gutenberg_ids"] == []

