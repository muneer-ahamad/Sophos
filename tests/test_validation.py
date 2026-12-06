
import pytest

from src.data.validation import (
    text_sha256,
    validate_document,
    validate_corpus,
    find_pattern_matches
)


def make_document(text=None, **overrides):

    if text is None:

        text = (
            "Socrates discussed wisdom and justice "
            "with his companions. "
        ) * 20

        text = text.strip()

    document = {
        "id": "test_document",
        "work_id": "test_work",
        "title": "Test Work",
        "author": "Test Author",
        "category": "philosophy",
        "language": "en",
        "dataset_version": "0.2.0",
        "is_collection": False,
        "document_type": "standalone",
        "normalized_sha256": text_sha256(text),
        "word_count": len(text.split()),
        "characters": len(text),
        "text": text
    }

    document.update(overrides)

    return document


def issue_codes(issues):

    return {
        issue["code"]
        for issue in issues
    }


def test_valid_document():

    assert validate_document(
        make_document()
    ) == []


def test_empty_document():

    issues = validate_document(
        make_document("")
    )

    assert "empty_document" in issue_codes(issues)


def test_missing_metadata():

    document = make_document()

    del document["author"]

    assert "missing_fields" in issue_codes(
        validate_document(document)
    )


def test_invalid_category():

    document = make_document(
        category="invalid"
    )

    assert "invalid_category" in issue_codes(
        validate_document(document)
    )


def test_invalid_text_type():

    document = make_document()

    document["text"] = None

    assert "invalid_text_type" in issue_codes(
        validate_document(document)
    )


def test_hash_mismatch():

    document = make_document(
        normalized_sha256="invalid_hash"
    )

    assert "hash_mismatch" in issue_codes(
        validate_document(document)
    )


def test_word_count_mismatch():

    document = make_document(word_count=0)

    assert "word_count_mismatch" in issue_codes(
        validate_document(document)
    )


def test_character_count_mismatch():

    document = make_document(characters=0)

    assert "character_count_mismatch" in issue_codes(
        validate_document(document)
    )


def test_control_character():

    document = make_document("Zeus\x00Athena")

    assert "control_characters" in issue_codes(
        validate_document(document)
    )


def test_not_normalized():

    document = make_document("Zeus\r\nAthena")

    assert "not_normalized" in issue_codes(
        validate_document(document)
    )


def test_gutenberg_boilerplate():

    document = make_document(
        "*** START OF THE PROJECT GUTENBERG EBOOK ***"
    )

    assert "gutenberg_marker" in issue_codes(
        validate_document(document)
    )


def test_editorial_contamination():

    document = make_document(
        "TRANSLATOR'S PREFACE\n\nExample text."
    )

    assert "translator_preface" in issue_codes(
        validate_document(document)
    )


def test_suspicious_character():

    document = make_document("Zeus¬Athena")

    assert "suspicious_character" in issue_codes(
        validate_document(document)
    )


def test_encoding_corruption():

    document = make_document("Socratesâ€™ wisdom")

    assert "possible_mojibake" in issue_codes(
        validate_document(document)
    )


def test_short_document():

    document = make_document("Zeus ruled Olympus.")

    assert "short_document" in issue_codes(
        validate_document(document)
    )


def test_valid_collection():

    document = make_document(
        is_collection=True,
        document_type="collection"
    )

    assert validate_document(document) == []


def test_collection_type_mismatch():

    document = make_document(
        is_collection=True,
        document_type="standalone"
    )

    assert "document_type_mismatch" in issue_codes(
        validate_document(document)
    )


def test_duplicate_document_id():

    first = make_document("Zeus ruled Olympus.")

    second = make_document("Athena represented wisdom.")

    results = validate_corpus([first, second])

    assert "duplicate_id" in issue_codes(
        results[1]["issues"]
    )


def test_duplicate_content():

    first = make_document(id="first")

    second = make_document(id="second")

    results = validate_corpus([first, second])

    assert "duplicate_content" in issue_codes(
        results[1]["issues"]
    )


def test_distinct_documents():

    first = make_document(
        "Zeus ruled Olympus.",
        id="first"
    )

    second = make_document(
        "Athena represented wisdom.",
        id="second"
    )

    results = validate_corpus([first, second])

    for result in results:

        assert not any(
            issue["severity"] == "error"
            for issue in result["issues"]
        )


def test_pattern_match_limit():

    matches = find_pattern_matches(
        "Zeus Zeus Zeus Zeus",
        "Zeus",
        limit=2
    )

    assert len(matches) == 2


def test_pattern_match_line_number():

    matches = find_pattern_matches(
        "Homer\nZeus\nAthena",
        "Zeus"
    )

    assert matches[0]["line"] == 2


def test_greek_characters_preserved():

    document = make_document(
        ("Ἀριστοτέλης discussed philosophy. " * 100).strip()
    )

    assert validate_document(document) == []


def test_previous_contamination():

    document = make_document(
        "the worst parts of the Gentile religions"
    )

    assert "previous_contamination" in issue_codes(
        validate_document(document)
    )


def test_invalid_record():

    results = validate_corpus([None])

    assert "invalid_record" in issue_codes(
        results[0]["issues"]
    )
