
from functools import lru_cache
from copy import deepcopy

from src.retrieval.reranker import retrieve_evidence


class CachedRetriever:

    def __init__(self, retriever, maxsize=256):

        self.retriever = retriever

        self._cached_search = lru_cache(
            maxsize=maxsize
        )(self._search)

    def _search(self, question, top_k):

        return retrieve_evidence(
            self.retriever,
            question,
            top_k=top_k
        )

    def search(self, question, top_k=5):

        normalized = " ".join(
            question.casefold().split()
        )

        return deepcopy(
            self._cached_search(
                normalized,
                top_k
            )
        )

    def stats(self):

        return self._cached_search.cache_info()._asdict()

    def clear(self):

        self._cached_search.cache_clear()
