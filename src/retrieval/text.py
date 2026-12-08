
import re
import unicodedata


TOKEN_PATTERN = re.compile(
    r"[^\W\d_]+(?:['’][^\W\d_]+)?",
    re.UNICODE
)


def tokenize(text):

    text = unicodedata.normalize("NFC", text)
    text = text.casefold()

    return TOKEN_PATTERN.findall(text)
