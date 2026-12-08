
import sys
import json
import re
import hashlib
import pickle
import time

from pathlib import Path
from collections import Counter

import numpy as np

from gensim.models import Word2Vec
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.text import tokenize


SOURCE = ROOT / "data/v2/processed/train.jsonl"
OUTPUT = ROOT / "artifacts/retrieval"

OUTPUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100
CHUNK_OVERLAP = 25
MIN_WORDS = 30
VECTOR_SIZE = 128
SEED = 42

EDITORIAL = re.compile(
    r"\b(?:"
    r"translator.s note|editor.s note|"
    r"bishop butler|present edition|"
    r"present translation|bibliography|"
    r"footnote|commentators"
    r")\b|_see_|\bpp?\.\s*\d+",
    re.IGNORECASE
)


def read_documents():

    with SOURCE.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def make_chunks(document):

    paragraphs = re.split(
        r"\n\s*\n", document["text"]
    )

    words = []
    paragraph_ids = []

    for index, paragraph in enumerate(paragraphs):

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if EDITORIAL.search(paragraph):
            continue

        paragraph = re.sub(
            r"\[\d+\]", "", paragraph
        )

        tokens = paragraph.split()

        words.extend(tokens)

        paragraph_ids.extend(
            [index] * len(tokens)
        )

    stride = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), stride):

        end = min(
            start + CHUNK_SIZE,
            len(words)
        )

        chunk_words = words[start:end]

        if len(chunk_words) < MIN_WORDS:
            break

        text = " ".join(chunk_words)

        fingerprint = (
            f"{document['id']}:{start}:{text}"
        )

        yield {
            "id": hashlib.sha256(
                fingerprint.encode("utf-8")
            ).hexdigest()[:24],
            "document_id": document["id"],
            "work_id": document["work_id"],
            "title": document["title"],
            "author": document["author"],
            "category": document["category"],
            "source_url": document.get("source_url"),
            "paragraph_start": paragraph_ids[start],
            "paragraph_end": paragraph_ids[end - 1],
            "text": text
        }

        if end == len(words):
            break


def main():

    started = time.perf_counter()

    documents = read_documents()

    chunks = []

    for document in documents:

        document_chunks = list(
            make_chunks(document)
        )

        chunks.extend(document_chunks)

        print(
            document["title"],
            "| chunks:", len(document_chunks),
            flush=True
        )

    assert chunks, "No chunks extracted"

    assert len({c["id"] for c in chunks}) == len(chunks)

    print("\nTotal chunks:", len(chunks))

    tokenized = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    assert all(tokenized), "Empty tokenized chunk"

    print("\nBuilding BM25 index...", flush=True)

    bm25 = BM25Okapi(tokenized)

    with (OUTPUT / "bm25.pkl").open("wb") as file:
        pickle.dump(bm25, file)

    print("\nTraining Word2Vec...", flush=True)

    # Train on paragraphs rather than overlapping
    # chunks to avoid duplicating training text.
    sentences = []

    for document in documents:

        for paragraph in re.split(
            r"\n\s*\n", document["text"]
        ):

            if EDITORIAL.search(paragraph):
                continue

            tokens = tokenize(paragraph)

            if len(tokens) >= 3:
                sentences.append(tokens)

    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=8,
        min_count=3,
        workers=2,
        sg=1,
        negative=10,
        epochs=15,
        seed=SEED
    )

    model.wv.save(
        str(OUTPUT / "word_vectors.kv")
    )

    print("Vocabulary:", len(model.wv))

    print("\nBuilding passage vectors...", flush=True)

    # IDF weighting reduces the influence of
    # common words in averaged word embeddings.
    document_frequency = Counter()

    for tokens in tokenized:
        document_frequency.update(set(tokens))

    idf = {
        word: float(
            np.log(
                (1 + len(chunks)) / (1 + frequency)
            ) + 1
        )
        for word, frequency
        in document_frequency.items()
    }

    vectors = np.zeros(
        (len(chunks), VECTOR_SIZE),
        dtype=np.float32
    )

    for index, tokens in enumerate(tokenized):

        words = [
            word for word in tokens
            if word in model.wv
        ]

        if not words:
            continue

        weights = np.array(
            [idf.get(word, 1.0) for word in words],
            dtype=np.float32
        )

        vector = np.average(
            model.wv[words],
            axis=0,
            weights=weights
        )

        norm = np.linalg.norm(vector)

        if norm > 0:
            vectors[index] = vector / norm

    np.save(
        OUTPUT / "passage_vectors.npy",
        vectors
    )

    (OUTPUT / "idf.json").write_text(
        json.dumps(idf),
        encoding="utf-8"
    )

    with (OUTPUT / "chunks.jsonl").open(
        "w", encoding="utf-8"
    ) as file:

        for chunk in chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    report = {
        "documents": len(documents),
        "chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_dimension": VECTOR_SIZE,
        "embedding_vocabulary": len(model.wv),
        "embedding_training_tokens": sum(
            len(sentence)
            for sentence in sentences
        ),
        "vector_shape": list(vectors.shape),
        "vector_memory_mib": (
            vectors.nbytes / 1024**2
        ),
        "zero_vectors": int(
            (np.linalg.norm(vectors, axis=1) == 0).sum()
        ),
        "categories": dict(
            Counter(c["category"] for c in chunks)
        ),
        "source_sha256": hashlib.sha256(
            SOURCE.read_bytes()
        ).hexdigest(),
        "seconds": time.perf_counter() - started
    }

    (OUTPUT / "index_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4))
    print("\nRETRIEVAL INDEX COMPLETE")


if __name__ == "__main__":
    main()
