
import sys
import json
import time
import statistics

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.tokenizer.character_tokenizer import (
    CharacterTokenizer
)


TOKENIZER_DIR = ROOT_DIR / "artifacts/tokenizers"

OUTPUT_DIR = ROOT_DIR / "experiments/tokenizer"

REPEATS = 5


def benchmark(tokenizer, text, cold_cache=False):

    encoding_times = []
    decoding_times = []

    ids = None
    decoded = None

    # Untimed warmup.
    warmup_ids = tokenizer.encode(text)

    tokenizer.decode(warmup_ids)

    del warmup_ids

    for _ in range(REPEATS):

        if cold_cache and isinstance(
            tokenizer, BPETokenizer
        ):

            tokenizer._encode_piece.cache_clear()

        start = time.perf_counter()

        ids = tokenizer.encode(text)

        encoding_times.append(
            time.perf_counter() - start
        )

        start = time.perf_counter()

        decoded = tokenizer.decode(ids)

        decoding_times.append(
            time.perf_counter() - start
        )

    encoding_time = statistics.median(
        encoding_times
    )

    decoding_time = statistics.median(
        decoding_times
    )

    return {
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
        "tokens": len(ids),
        "characters_per_token": (
            len(text) / len(ids)
        ),
        "median_encoding_seconds": encoding_time,
        "median_decoding_seconds": decoding_time,
        "encoding_characters_per_second": (
            len(text) / encoding_time
        ),
        "decoding_characters_per_second": (
            len(text) / decoding_time
        ),
        "unknown_tokens": ids.count(
            tokenizer.unk_id
        ),
        "lossless_roundtrip": decoded == text,
        "estimated_int64_tensor_mib": (
            len(ids) * 8 / 1024**2
        )
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    character = CharacterTokenizer.load(
        TOKENIZER_DIR / "character_tokenizer.json"
    )

    bpe = BPETokenizer.load(
        TOKENIZER_DIR / "bpe_tokenizer.json"
    )

    configurations = [
        ("Character", character, False),
        ("BPE Cold", bpe, True),
        ("BPE Warm", bpe, False)
    ]

    report = {
        "repeats": REPEATS,
        "splits": {}
    }

    print("=" * 85)
    print("SOPHOS - TOKENIZER PERFORMANCE BENCHMARK")
    print("=" * 85)

    for split in ["train", "val"]:

        text = (
            ROOT_DIR /
            f"data/processed/{split}.txt"
        ).read_text(encoding="utf-8")

        print(f"\n{split.upper()} SET")

        print("-" * 85)

        print(
            f"{'Tokenizer':<15}"
            f"{'Tokens':>12}"
            f"{'Encode(s)':>12}"
            f"{'Decode(s)':>12}"
            f"{'Chars/sec':>15}"
            f"{'Lossless':>12}"
        )

        report["splits"][split] = {}

        for name, tokenizer, cold_cache in configurations:

            result = benchmark(
                tokenizer,
                text,
                cold_cache=cold_cache
            )

            report["splits"][split][name] = result

            print(
                f"{name:<15}"
                f"{result['tokens']:>12,}"
                f"{result['median_encoding_seconds']:>12.4f}"
                f"{result['median_decoding_seconds']:>12.4f}"
                f"{result['encoding_characters_per_second']:>15,.0f}"
                f"{str(result['lossless_roundtrip']):>12}"
            )

        char_result = report["splits"][split]["Character"]

        bpe_result = report["splits"][split]["BPE Warm"]

        print("\nCOMPRESSION SUMMARY")

        print(
            f"Compression ratio: "
            f"{char_result['tokens'] / bpe_result['tokens']:.4f}x"
        )

        print(
            f"Character tensor: "
            f"{char_result['estimated_int64_tensor_mib']:.2f} MiB"
        )

        print(
            f"BPE tensor: "
            f"{bpe_result['estimated_int64_tensor_mib']:.2f} MiB"
        )

        print(
            f"Character unknown tokens: "
            f"{char_result['unknown_tokens']:,}"
        )

        print(
            f"BPE unknown tokens: "
            f"{bpe_result['unknown_tokens']:,}"
        )

    output_path = (
        OUTPUT_DIR / "tokenizer_benchmark.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nBENCHMARK COMPLETED")

    print(f"Report: {output_path}")


if __name__ == "__main__":

    main()
