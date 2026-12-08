
import re
import hashlib


EDITORIAL_HEADING = re.compile(
    r"^(?:preface|introduction|translator.s note|"
    r"editor.s note|contents|bibliography|index|"
    r"footnotes|appendix)\b",
    re.IGNORECASE
)

BODY_HEADING = re.compile(
    r"^(?:book|chapter|section|part|life of|"
    r"canto|act|scene)\b",
    re.IGNORECASE
)


def clean_paragraph(text):

    text = re.sub(
        r"\[Footnote\b.*?\]",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_paragraphs(text):

    paragraphs = re.split(r"\n\s*\n", text)
    editorial_section = False

    for index, paragraph in enumerate(paragraphs):

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(paragraph.split()) <= 15:

            if EDITORIAL_HEADING.match(paragraph):
                editorial_section = True
                continue

            if BODY_HEADING.match(paragraph):
                editorial_section = False
                continue

        if editorial_section:
            continue

        if paragraph.lower().startswith(
            ("[footnote", "footnote", "project gutenberg")
        ):
            continue

        cleaned = clean_paragraph(paragraph)

        if len(cleaned.split()) < 10:
            continue

        yield index, cleaned


def extract_passages(
    document,
    nlp,
    min_words=40,
    max_words=110
):

    for paragraph_index, paragraph in extract_paragraphs(
        document["text"]
    ):

        parsed = nlp(paragraph)

        buffer = []
        word_count = 0
        passage_index = 0

        def make_passage(sentences, index):

            text = " ".join(sentences).strip()

            passage_id = hashlib.sha256(
                (
                    document["id"]
                    + str(paragraph_index)
                    + str(index)
                    + text
                ).encode("utf-8")
            ).hexdigest()[:24]

            return {
                "passage_id": passage_id,
                "document_id": document["id"],
                "work_id": document["work_id"],
                "title": document["title"],
                "author": document["author"],
                "category": document["category"],
                "paragraph_index": paragraph_index,
                "text": text
            }

        for sentence in parsed.sents:

            sentence_text = sentence.text.strip()
            sentence_words = len(sentence_text.split())

            if sentence_words > max_words:

                if word_count >= min_words:
                    yield make_passage(
                        buffer, passage_index
                    )
                    passage_index += 1

                buffer = []
                word_count = 0
                continue

            if word_count + sentence_words > max_words:

                if word_count >= min_words:
                    yield make_passage(
                        buffer, passage_index
                    )
                    passage_index += 1

                buffer = []
                word_count = 0

            buffer.append(sentence_text)
            word_count += sentence_words

        if word_count >= min_words:
            yield make_passage(
                buffer, passage_index
            )
