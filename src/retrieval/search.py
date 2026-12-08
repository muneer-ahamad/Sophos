
import json
import pickle

from pathlib import Path

import numpy as np

from gensim.models import KeyedVectors

from src.retrieval.text import tokenize


class HybridRetriever:

    def __init__(self, index_directory):

        directory = Path(index_directory)

        with (directory / "chunks.jsonl").open(
            encoding="utf-8"
        ) as file:

            self.chunks = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        # Only load this pickle from our own
        # trusted, locally generated index.
        with (directory / "bm25.pkl").open("rb") as file:
            self.bm25 = pickle.load(file)

        self.word_vectors = KeyedVectors.load(
            str(directory / "word_vectors.kv")
        )

        self.passage_vectors = np.load(
            directory / "passage_vectors.npy",
            allow_pickle=False
        )

        self.idf = json.loads(
            (directory / "idf.json").read_text(
                encoding="utf-8"
            )
        )

        assert len(self.chunks) == len(
            self.passage_vectors
        )

        assert len(self.chunks) == self.bm25.corpus_size

    def encode_query(self, query):

        words = [
            word for word in tokenize(query)
            if word in self.word_vectors
        ]

        if not words:
            return None

        weights = np.array(
            [self.idf.get(word, 1.0) for word in words],
            dtype=np.float32
        )

        vector = np.average(
            self.word_vectors[words],
            axis=0,
            weights=weights
        )

        norm = np.linalg.norm(vector)

        if norm == 0:
            return None

        return vector / norm

    def search(
        self,
        query,
        top_k=5,
        candidate_k=50,
        mode="hybrid",
        category=None,
        rrf_constant=60
    ):

        if mode not in {
            "bm25", "semantic", "hybrid"
        }:
            raise ValueError("Invalid retrieval mode")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Invalid result count")

        tokens = tokenize(query)

        if not tokens:
            return []

        lexical = self.bm25.get_scores(tokens)

        query_vector = self.encode_query(query)

        semantic = (
            self.passage_vectors @ query_vector
            if query_vector is not None
            else None
        )

        allowed = np.array([
            index
            for index, chunk in enumerate(self.chunks)
            if category is None
            or chunk["category"] == category
        ], dtype=np.int64)

        if len(allowed) == 0:
            return []

        rankings = []

        if mode in {"bm25", "hybrid"}:

            ranked = allowed[
                np.argsort(-lexical[allowed])
            ]

            ranked = [
                int(index)
                for index in ranked
                if lexical[index] > 0
            ][:candidate_k]

            rankings.append(ranked)

        if (
            mode in {"semantic", "hybrid"}
            and semantic is not None
        ):

            ranked = allowed[
                np.argsort(-semantic[allowed])
            ]

            ranked = [
                int(index)
                for index in ranked
                if semantic[index] > 0
            ][:candidate_k]

            rankings.append(ranked)

        scores = {}

        for ranking in rankings:

            for rank, index in enumerate(
                ranking, start=1
            ):

                scores[index] = (
                    scores.get(index, 0.0)
                    + 1 / (rrf_constant + rank)
                )

        selected = sorted(
            scores,
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        results = []

        for index in selected:

            results.append({
                **self.chunks[index],
                "score": float(scores[index]),
                "bm25_score": float(lexical[index]),
                "semantic_score": (
                    float(semantic[index])
                    if semantic is not None
                    else None
                )
            })

        return results
