
import re

from src.retrieval.query import (
    expand_query,
    term_coverage
)


EDITORIAL_PATTERN = re.compile(
    r"\b(?:"
    r"present translation|present edition|"
    r"translator.s note|editor.s note|"
    r"summary of book|see note|"
    r"manuscripts|commentators|"
    r"bishop butler"
    r")\b|\bpp?\.\s*\d+",
    re.IGNORECASE
)

MYTHOLOGY_ENTITIES = {
    "zeus", "cronus", "cronos", "kronos",
    "prometheus", "hera", "poseidon",
    "jason", "medea", "athena", "athene",
    "heracles", "hercules", "aphrodite",
    "apollo", "artemis", "hades",
    "titans", "argonauts"
}


def retrieve_evidence(
    retriever,
    question,
    top_k=5,
    candidate_k=60
):

    expanded = expand_query(question)

    if not expanded:
        return []

    candidates = retriever.search(
        expanded,
        top_k=candidate_k,
        candidate_k=candidate_k,
        mode="bm25"
    )

    if not candidates:
        return []

    query_words = set(expanded.split())

    mythology_query = bool(
        query_words & MYTHOLOGY_ENTITIES
    )

    maximum_bm25 = max(
        item["bm25_score"]
        for item in candidates
    )

    reranked = []

    for item in candidates:

        passage = item["text"]

        coverage = term_coverage(
            question, passage
        )

        lexical = (
            item["bm25_score"] /
            max(maximum_bm25, 1e-8)
        )

        score = (
            0.55 * lexical
            + 0.45 * coverage
        )

        if mythology_query:

            if item["category"] == "mythology":
                score += 0.15

            elif item["category"] == "drama":
                score -= 0.08

        editorial = bool(
            EDITORIAL_PATTERN.search(passage)
        )

        if editorial:
            score -= 0.30

        if coverage == 0:
            continue

        reranked.append({
            **item,
            "query_coverage": coverage,
            "editorial_warning": editorial,
            "rerank_score": score
        })

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Suppress overlapping passages.
    selected = []

    for item in reranked:

        overlapping = any(
            previous["document_id"]
            == item["document_id"]
            and previous["paragraph_start"]
            <= item["paragraph_end"]
            and item["paragraph_start"]
            <= previous["paragraph_end"]
            for previous in selected
        )

        if overlapping:
            continue

        selected.append(item)

        if len(selected) >= top_k:
            break

    return selected
