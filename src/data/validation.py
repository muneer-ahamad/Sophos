
import hashlib
import re
import unicodedata

from collections import Counter

from src.data.normalization import normalize_text


REQUIRED_FIELDS = {
    "id",
    "work_id",
    "title",
    "author",
    "category",
    "language",
    "dataset_version",
    "is_collection",
    "document_type",
    "normalized_sha256",
    "word_count",
    "characters",
    "text"
}


VALID_CATEGORIES = {
    "mythology",
    "philosophy",
    "history",
    "drama",
    "biography",
    "fables",
    "other"
}


BOILERPLATE_PATTERNS = {
    "gutenberg_marker": (
        r"\*{3}\s*(?:START|END) OF "
        r"(?:THE|THIS) PROJECT GUTENBERG"
    ),

    "gutenberg_license": (
        r"Project Gutenberg(?:-tm)? License"
    ),

    "gutenberg_ebook": (
        r"Project Gutenberg(?:-tm)? eBook"
    ),

    "transcriber_note": (
        r"(?im)^\s*transcriber['’]?s? notes?\s*[:.]?"
    ),
   
    "production_credit": (
        r"(?im)^[ \t]*"
        r"(?:this (?:ebook|e-book|etext) was )?"
        r"produced by\b[^\n]{0,200}"
        r"(?:project gutenberg|"
        r"distributed proofreaders|"
        r"proofreading team|"
        r"pgdp\.net)"
    )
}


EDITORIAL_PATTERNS = {
    "translator_preface": (
        r"(?im)^\s*translator['’]s?\s+"
        r"(?:preface|introduction|note)\b"
    ),

    "editor_preface": (
        r"(?im)^\s*editor['’]s?\s+"
        r"(?:preface|introduction|note)\b"
    ),

    "introduction_heading": (
        r"(?im)^[ \t]*introduction[ \t]*$"
    ),

    "footnote_marker": (
        r"\[Footnote\b"
    ),

    "previous_contamination": (
        r"the worst parts of the Gentile religions"
    )
}


SUSPICIOUS_CHARACTERS = {
    "\ufffd": "Unicode replacement character",
    "¬": "Possible scanning artifact",
    "|": "Vertical bar",
    "^": "Caret",
    "{": "Opening curly brace",
    "}": "Closing curly brace"
}


MOJIBAKE_PATTERNS = [
    "â€™",
    "â€œ",
    "â€",
    "Ã©",
    "Ã¨",
    "ï»¿"
]


def make_issue(severity, code, message, **details):

    return {
        "severity": severity,
        "code": code,
        "message": message,
        **details
    }


def text_sha256(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def find_pattern_matches(text, pattern, limit=3):

    matches = []

    for match in re.finditer(
        pattern,
        text,
        flags=re.IGNORECASE
    ):

        start = max(0, match.start() - 60)

        end = min(
            len(text),
            match.end() + 60
        )

        matches.append({
            "position": match.start(),
            "line": text.count(
                "\n", 0, match.start()
            ) + 1,
            "context": text[start:end]
        })

        if len(matches) >= limit:
            break

    return matches


def validate_document(document):

    issues = []

    missing = REQUIRED_FIELDS - document.keys()

    if missing:

        issues.append(
            make_issue(
                "error",
                "missing_fields",
                f"Missing fields: {sorted(missing)}"
            )
        )

        return issues

    text = document["text"]

    if not isinstance(text, str):

        issues.append(
            make_issue(
                "error",
                "invalid_text_type",
                "Document text must be a string"
            )
        )

        return issues

    if not text.strip():

        issues.append(
            make_issue(
                "error",
                "empty_document",
                "Document contains no text"
            )
        )

    for field in [
        "id",
        "work_id",
        "title",
        "author",
        "language",
        "dataset_version"
    ]:

        value = document[field]

        if (
            not isinstance(value, str)
            or not value.strip()
        ):

            issues.append(
                make_issue(
                    "error",
                    "invalid_metadata",
                    f"Invalid metadata field: {field}"
                )
            )

    if document["category"] not in VALID_CATEGORIES:

        issues.append(
            make_issue(
                "error",
                "invalid_category",
                "Unrecognized literary category"
            )
        )

    if type(document["is_collection"]) is not bool:

        issues.append(
            make_issue(
                "error",
                "invalid_collection_flag",
                "is_collection must be a boolean"
            )
        )

    expected_type = (
        "collection"
        if document["is_collection"]
        else "standalone"
    )

    if document["document_type"] != expected_type:

        issues.append(
            make_issue(
                "error",
                "document_type_mismatch",
                "Collection metadata is inconsistent"
            )
        )

    actual_hash = text_sha256(text)

    if actual_hash != document["normalized_sha256"]:

        issues.append(
            make_issue(
                "error",
                "hash_mismatch",
                "Normalized text hash does not match"
            )
        )

    actual_words = len(text.split())

    if actual_words != document["word_count"]:

        issues.append(
            make_issue(
                "error",
                "word_count_mismatch",
                "Recorded word count is incorrect",
                expected=document["word_count"],
                actual=actual_words
            )
        )

    if len(text) != document["characters"]:

        issues.append(
            make_issue(
                "error",
                "character_count_mismatch",
                "Recorded character count is incorrect"
            )
        )

    if normalize_text(text) != text:

        issues.append(
            make_issue(
                "error",
                "not_normalized",
                "Text fails normalization check"
            )
        )

    control_characters = Counter(
        char
        for char in text
        if unicodedata.category(char) == "Cc"
        and char != "\n"
    )

    if control_characters:

        issues.append(
            make_issue(
                "error",
                "control_characters",
                "Unexpected control characters detected",
                characters={
                    f"U+{ord(char):04X}": count
                    for char, count
                    in control_characters.items()
                }
            )
        )

    if 0 < actual_words < 100:

        issues.append(
            make_issue(
                "warning",
                "short_document",
                "Document contains fewer than 100 words",
                word_count=actual_words
            )
        )

    for name, pattern in BOILERPLATE_PATTERNS.items():

        matches = find_pattern_matches(
            text, pattern
        )

        if matches:

            issues.append(
                make_issue(
                    "warning",
                    name,
                    "Possible residual boilerplate",
                    examples=matches
                )
            )

    for name, pattern in EDITORIAL_PATTERNS.items():

        matches = find_pattern_matches(
            text, pattern
        )

        if matches:

            issues.append(
                make_issue(
                    "warning",
                    name,
                    "Possible editorial contamination",
                    examples=matches
                )
            )

    for character, description in (
        SUSPICIOUS_CHARACTERS.items()
    ):

        count = text.count(character)

        if count:

            issues.append(
                make_issue(
                    "warning",
                    "suspicious_character",
                    description,
                    character=character,
                    unicode=f"U+{ord(character):04X}",
                    count=count,
                    examples=find_pattern_matches(
                        text,
                        re.escape(character)
                    )
                )
            )

    for pattern in MOJIBAKE_PATTERNS:

        if pattern in text:

            issues.append(
                make_issue(
                    "warning",
                    "possible_mojibake",
                    "Possible encoding corruption",
                    pattern=pattern,
                    examples=find_pattern_matches(
                        text,
                        re.escape(pattern)
                    )
                )
            )

    return issues


def validate_corpus(documents):

    results = []

    seen_ids = set()

    seen_hashes = {}

    for index, document in enumerate(documents):

        if not isinstance(document, dict):

            results.append({
                "id": f"record_{index}",
                "issues": [
                    make_issue(
                        "error",
                        "invalid_record",
                        "Record must be a JSON object"
                    )
                ]
            })

            continue

        document_id = document.get(
            "id",
            f"record_{index}"
        )

        issues = validate_document(document)

        if isinstance(document_id, str):

            if document_id in seen_ids:

                issues.append(
                    make_issue(
                        "error",
                        "duplicate_id",
                        "Duplicate document ID"
                    )
                )

            seen_ids.add(document_id)

        text = document.get("text")

        if isinstance(text, str) and text.strip():

            digest = text_sha256(text)

            if digest in seen_hashes:

                issues.append(
                    make_issue(
                        "error",
                        "duplicate_content",
                        "Exact duplicate document",
                        duplicate_of=seen_hashes[digest]
                    )
                )

            else:

                seen_hashes[digest] = document_id

        results.append({
            "id": document_id,
            "title": document.get("title"),
            "issues": issues
        })

    return results
