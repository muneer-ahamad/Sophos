
import sys
import json
import time
import statistics

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assistant.engine import SophosAssistant


QUESTIONS = [
    "Who is Zeus?",
    "Why did Cronus swallow his children?",
    "Who stole fire for humanity?",
    "What was Jason searching for?",
    "How did Medea help Jason?",
    "What things are within our control?",
    "What is happiness according to Aristotle?",
    "What is the purpose of tragedy?",
    "What caused the Peloponnesian War?",
    "Tell me about the expedition of Cyrus."
]


def summarize(values):

    ordered = sorted(values)

    return {
        "requests": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": ordered[
            max(0, (95 * len(ordered) + 99) // 100 - 1)
        ],
        "min_ms": min(values),
        "max_ms": max(values)
    }


def benchmark(assistant, repeats, clear_cache):

    latencies = []

    for _ in range(repeats):

        for question in QUESTIONS:

            if clear_cache:
                assistant.cached_retriever.clear()

            assistant.reset()

            start = time.perf_counter()

            assistant.respond(question)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    return summarize(latencies)


def main():

    start = time.perf_counter()

    assistant = SophosAssistant(
        ROOT / "artifacts/retrieval"
    )

    startup_seconds = time.perf_counter() - start

    # Warm up libraries and retrieval operations.
    assistant.respond(QUESTIONS[0])
    assistant.reset()

    cold = benchmark(
        assistant,
        repeats=5,
        clear_cache=True
    )

    assistant.cached_retriever.clear()

    # Populate cache.
    for question in QUESTIONS:
        assistant.respond(question)

    warm = benchmark(
        assistant,
        repeats=20,
        clear_cache=False
    )

    report = {
        "startup_seconds": startup_seconds,
        "cold_cache": cold,
        "warm_cache": warm,
        "mean_speedup": (
            cold["mean_ms"] /
            max(warm["mean_ms"], 1e-9)
        ),
        "cache_statistics":
            assistant.cached_retriever.stats()
    }

    output = ROOT / "experiments/assistant"
    output.mkdir(parents=True, exist_ok=True)

    (output / "benchmark_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nSOPHOS PERFORMANCE BENCHMARK")
    print("=" * 60)
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
