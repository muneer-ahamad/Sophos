
import sys
import json
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval.search import HybridRetriever


retriever = HybridRetriever(
    ROOT / "artifacts/retrieval"
)

OUTPUT = ROOT / "experiments/retrieval"
OUTPUT.mkdir(parents=True, exist_ok=True)

TESTS = [
    (
        "Who is Zeus?",
        ["hesiod_homerica_collection"]
    ),
    (
        "Why did Cronus swallow his children?",
        ["hesiod_homerica_collection"]
    ),
    (
        "Who stole fire for humanity?",
        ["hesiod_homerica_collection"]
    ),
    (
        "What was Jason searching for?",
        ["apollonius_argonautica"]
    ),
    (
        "How did Medea help Jason?",
        ["apollonius_argonautica"]
    ),
    (
        "What things are within our control?",
        ["epictetus_enchiridion"]
    ),
    (
        "What is happiness according to Aristotle?",
        ["aristotle_nicomachean_ethics"]
    ),
    (
        "What is the immortality of the soul?",
        ["plato_phaedo"]
    ),
    (
        "What caused the Peloponnesian War?",
        ["thucydides_peloponnesian_war"]
    ),
    (
        "Why did Antigone bury her brother?",
        ["sophocles_oedipus_trilogy"]
    ),
    (
        "What is the purpose of tragedy?",
        ["aristotle_poetics"]
    ),
    (
        "Tell me about the expedition of Cyrus.",
        ["xenophon_anabasis"]
    )
]

report = {}
all_results = []

for mode in ["bm25", "semantic", "hybrid"]:

    hits = 0
    reciprocal_ranks = []
    latencies = []

    print("\n" + "=" * 70)
    print("MODE:", mode.upper())

    for question, expected in TESTS:

        started = time.perf_counter()

        results = retriever.search(
            question,
            top_k=5,
            mode=mode
        )

        latency = (
            time.perf_counter() - started
        ) * 1000

        latencies.append(latency)

        rank = next(
            (
                index
                for index, result in enumerate(
                    results, start=1
                )
                if result["document_id"] in expected
            ),
            None
        )

        hits += int(rank is not None)

        reciprocal_ranks.append(
            1 / rank if rank else 0.0
        )

        print("\nQUESTION:", question)
        print("Expected source rank:", rank)

        if results:

            best = results[0]

            print("TOP SOURCE:", best["title"])
            print("PASSAGE:", best["text"])

        all_results.append({
            "mode": mode,
            "question": question,
            "expected_documents": expected,
            "first_expected_rank": rank,
            "latency_ms": latency,
            "results": results
        })

    report[mode] = {
        "queries": len(TESTS),
        "source_hit_at_5": hits / len(TESTS),
        "source_mrr_at_5": (
            sum(reciprocal_ranks) / len(TESTS)
        ),
        "average_latency_ms": (
            sum(latencies) / len(latencies)
        )
    }

print("\nWORD EMBEDDING RELATIONSHIPS")

neighbors = {}

for word in [
    "zeus", "socrates", "athens",
    "virtue", "jason", "soul"
]:

    if word in retriever.word_vectors:

        similar = retriever.word_vectors.most_similar(
            word, topn=8
        )

        neighbors[word] = [
            [name, float(score)]
            for name, score in similar
        ]

        print(word, ":", neighbors[word])

report["word_neighbors"] = neighbors

(OUTPUT / "evaluation_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

(OUTPUT / "search_results.json").write_text(
    json.dumps(
        all_results,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nFINAL RETRIEVAL REPORT")
print(json.dumps(report, indent=4))
