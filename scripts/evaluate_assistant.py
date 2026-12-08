
import sys
import json
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assistant.engine import SophosAssistant
from src.retrieval.reranker import retrieve_evidence


assistant = SophosAssistant(
    ROOT / "artifacts/retrieval"
)

TESTS = [
    ("Hello", "greeting"),
    ("Who are you?", "identity"),
    ("What can you help me with?", "identity"),
    ("Who is Zeus?", "knowledge"),
    ("Why did Cronus swallow his children?", "knowledge"),
    ("Who stole fire for humanity?", "knowledge"),
    ("What was Jason searching for?", "knowledge"),
    ("How did Medea help Jason?", "knowledge"),
    ("What things are within our control?", "knowledge"),
    ("What is happiness according to Aristotle?", "knowledge"),
    ("What is the immortality of the soul?", "knowledge"),
    ("What caused the Peloponnesian War?", "knowledge"),
    ("Why did Antigone bury her brother?", "knowledge"),
    ("What is the purpose of tragedy?", "knowledge"),
    ("Tell me about the expedition of Cyrus.", "knowledge"),
    ("Which work is that from?", "source_followup"),
    ("Tell me more", "followup"),
    ("Tell me an ancient Greek story.", "random_passage"),
    ("Write a Python program.", "out_of_domain"),
    ("I love artificial intelligence.", "out_of_domain"),
    ("What was Plato's favorite color?", "uncertain"),
    ("What was Socrates' favorite food?", "uncertain"),
    ("Thank you", "gratitude")
]

EXPECTED_SOURCES = {
    "Who is Zeus?":
        "hesiod_homerica_collection",
    "Why did Cronus swallow his children?":
        "hesiod_homerica_collection",
    "Who stole fire for humanity?":
        "hesiod_homerica_collection",
    "What was Jason searching for?":
        "apollonius_argonautica",
    "How did Medea help Jason?":
        "apollonius_argonautica",
    "What things are within our control?":
        "epictetus_enchiridion",
    "What is happiness according to Aristotle?":
        "aristotle_nicomachean_ethics",
    "What is the immortality of the soul?":
        "plato_phaedo",
    "What caused the Peloponnesian War?":
        "thucydides_peloponnesian_war",
    "Why did Antigone bury her brother?":
        "sophocles_oedipus_trilogy",
    "What is the purpose of tragedy?":
        "aristotle_poetics",
    "Tell me about the expedition of Cyrus.":
        "xenophon_anabasis"
}

results = []
correct_intents = 0
source_hits = 0
reciprocal_ranks = []
response_source_hits = 0

for question, expected_intent in TESTS:

    started = time.perf_counter()

    response = assistant.respond(question)

    latency = (
        time.perf_counter() - started
    ) * 1000

    intent_correct = (
        response["intent"] == expected_intent
    )

    correct_intents += int(intent_correct)

    record = {
        "question": question,
        "expected_intent": expected_intent,
        "intent_correct": intent_correct,
        "latency_ms": latency,
        **response
    }

    if question in EXPECTED_SOURCES:

        expected = EXPECTED_SOURCES[question]

        candidates = retrieve_evidence(
            assistant.retriever,
            question,
            top_k=5
        )

        rank = next(
            (
                index
                for index, candidate in enumerate(
                    candidates, start=1
                )
                if candidate["document_id"] == expected
            ),
            None
        )

        source_hits += int(rank is not None)

        reciprocal_ranks.append(
            1 / rank if rank else 0.0
        )

        response_hit = any(
            source["document_id"] == expected
            for source in response["sources"]
        )

        response_source_hits += int(response_hit)

        record["expected_source"] = expected
        record["expected_source_rank"] = rank
        record["response_source_correct"] = response_hit

    results.append(record)

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("INTENT:", response["intent"])
    print("ANSWER:", response["answer"])

report = {
    "total_tests": len(TESTS),
    "intent_accuracy": (
        correct_intents / len(TESTS)
    ),
    "knowledge_queries": len(EXPECTED_SOURCES),
    "reranked_source_hit_at_5": (
        source_hits / len(EXPECTED_SOURCES)
    ),
    "reranked_source_mrr_at_5": (
        sum(reciprocal_ranks) /
        len(EXPECTED_SOURCES)
    ),
    "response_source_accuracy": (
        response_source_hits /
        len(EXPECTED_SOURCES)
    ),
    "average_latency_ms": (
        sum(r["latency_ms"] for r in results)
        / len(results)
    )
}

output = ROOT / "experiments/assistant"
output.mkdir(parents=True, exist_ok=True)

(output / "evaluation_report.json").write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

(output / "responses.json").write_text(
    json.dumps(
        results,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nFINAL ASSISTANT REPORT")
print(json.dumps(report, indent=4))
