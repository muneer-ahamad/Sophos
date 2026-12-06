
import re
import unicodedata


UNWANTED_CHARACTERS = {
    "\ufeff",  # Byte order mark
    "\u200b",  # Zero-width space
    "\u2060",  # Word joiner
    "\u00ad",  # Soft hyphen
}


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode using NFC canonical composition.
    """

    return unicodedata.normalize("NFC", text)


def normalize_line_endings(text: str) -> str:
    """
    Convert line endings to Unix-style newlines.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text


def remove_invisible_characters(text: str) -> str:
    """
    Remove selected unwanted invisible characters
    and control characters, preserving tabs and newlines.
    """

    return "".join(
        char
        for char in text
        if char not in UNWANTED_CHARACTERS
        and (
            unicodedata.category(char) != "Cc"
            or char in "\n\t"
        )
    )


def normalize_whitespace(text: str) -> str:
    """
    Standardize whitespace while preserving paragraphs,
    poetry, and meaningful indentation.
    """

    text = text.replace("\u00a0", " ")
    text = text.replace("\u202f", " ")
    text = text.replace("\t", "    ")

    # Remove trailing whitespace from each line
    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove empty lines at document boundaries
    return text.strip("\n")


def normalize_text(text: str) -> str:
    """
    Execute the complete text normalization pipeline.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = normalize_line_endings(text)

    text = remove_invisible_characters(text)

    text = normalize_unicode(text)

    text = normalize_whitespace(text)

    return text
