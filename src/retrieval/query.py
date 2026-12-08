
from src.retrieval.text import tokenize


ALIASES = {
    "cronus": ("cronus", "cronos", "kronos"),
    "cronos": ("cronus", "cronos", "kronos"),
    "kronos": ("cronus", "cronos", "kronos"),
    "hercules": ("hercules", "heracles", "herakles"),
    "heracles": ("hercules", "heracles", "herakles"),
    "odysseus": ("odysseus", "ulysses"),
    "ulysses": ("odysseus", "ulysses"),
    "achilles": ("achilles", "achilleus"),
    "athena": ("athena", "athene"),
    "ajax": ("ajax", "aias"),
    "control": ("control", "power"),
    "swallow": ("swallow", "swallowed", "devoured"),
    "searching": ("searching", "seeking", "quest"),
    "humanity": ("humanity", "men", "mankind"),
    "stole": ("stole", "stolen"),
}

STOPWORDS = set("""
a an the is are was were be been being
who what when where why how which
do does did can could would should
me my you your our their his her its
it this that these those
of to for from in on at by with about
and or as tell explain describe
please according
""".split())


def content_terms(query):

    return list(dict.fromkeys(
        word for word in tokenize(query)
        if word not in STOPWORDS
    ))


def expand_query(query):

    terms = content_terms(query)

    expanded = []

    for term in terms:

        expanded.extend(
            ALIASES.get(term, (term,))
        )

    return " ".join(dict.fromkeys(expanded))


def term_coverage(query, passage):

    terms = content_terms(query)
    passage_words = set(tokenize(passage))

    if not terms:
        return 0.0

    matched = sum(
        any(
            variant in passage_words
            for variant in ALIASES.get(
                term, (term,)
            )
        )
        for term in terms
    )

    return matched / len(terms)
