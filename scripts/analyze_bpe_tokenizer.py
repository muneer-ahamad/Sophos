
import sys
import json

from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.tokenizer.bpe_tokenizer import BPETokenizer


TOKENIZER_PATH = (
    ROOT_DIR /
    "artifacts/tokenizers/bpe_tokenizer.json"
)

OUTPUT_DIR = ROOT_DIR / "experiments/tokenizer"


def display_token(token):

    return repr(
        token.decode("utf-8", errors="replace")
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer = BPETokenizer.load(
        TOKENIZER_PATH
    )

    vocabulary = {
        token_id: token
        for token_id, token in tokenizer.vocab.items()
        if token_id >= tokenizer.BYTE_OFFSET
    }

    lengths = Counter(
        len(token)
        for token in vocabulary.values()
    )

    print("=" * 60)
    print("SOPHOS - BPE VOCABULARY ANALYSIS")
    print("=" * 60)

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    print(f"Base byte tokens: 256")

    print(f"Learned merges: {len(tokenizer.merges)}")

    print(
        f"Average token byte length: "
        f"{sum(map(len, vocabulary.values())) / len(vocabulary):.4f}"
    )

    print(
        f"Maximum token byte length: "
        f"{max(map(len, vocabulary.values()))}"
    )

    print("\nTOKEN BYTE LENGTH DISTRIBUTION")
    print("-" * 60)

    for length, count in sorted(lengths.items()):

        print(f"{length:3d} bytes: {count:5d} tokens")

    longest = sorted(
        vocabulary.items(),
        key=lambda item: (-len(item[1]), item[0])
    )[:20]

    print("\nLONGEST VOCABULARY TOKENS")
    print("-" * 60)

    for token_id, token in longest:

        print(
            f"{token_id:4d} | "
            f"{len(token):2d} bytes | "
            f"{display_token(token)}"
        )

    report = {
        "vocab_size": tokenizer.vocab_size,
        "learned_merges": len(tokenizer.merges),
        "byte_length_distribution": dict(lengths),
        "splits": {}
    }

    split_counts = {}

    for split in ["train", "val"]:

        text = (
            ROOT_DIR /
            f"data/processed/{split}.txt"
        ).read_text(encoding="utf-8")

        ids = tokenizer.encode(text)

        counts = Counter(ids)

        split_counts[split] = counts

        used_tokens = len(counts)

        utilization = (
            used_tokens / len(vocabulary)
        ) * 100

        whitespace_tokens = sum(
            count
            for token_id, count in counts.items()
            if tokenizer.vocab[token_id].isspace()
        )

        whitespace_percentage = (
            whitespace_tokens / len(ids)
        ) * 100

        base_byte_occurrences = sum(
            count
            for token_id, count in counts.items()
            if 4 <= token_id < 260
        )

        merged_occurrences = sum(
            count
            for token_id, count in counts.items()
            if token_id >= 260
        )

        metrics = {
            "total_tokens": len(ids),
            "used_vocabulary_tokens": used_tokens,
            "unused_vocabulary_tokens": (
                len(vocabulary) - used_tokens
            ),
            "vocabulary_utilization_percent": utilization,
            "whitespace_tokens": whitespace_tokens,
            "whitespace_percentage": whitespace_percentage,
            "base_byte_occurrences": base_byte_occurrences,
            "merged_token_occurrences": merged_occurrences,
            "merged_token_percentage": (
                merged_occurrences / len(ids) * 100
            ),
            "top_tokens": [
                {
                    "id": token_id,
                    "token": display_token(
                        tokenizer.vocab[token_id]
                    ),
                    "count": count
                }
                for token_id, count
                in counts.most_common(30)
            ]
        }

        report["splits"][split] = metrics

        print(f"\n{split.upper()} VOCABULARY USAGE")
        print("-" * 60)

        print(f"Total tokens: {len(ids):,}")

        print(f"Used vocabulary: {used_tokens:,}")

        print(
            f"Vocabulary utilization: "
            f"{utilization:.2f}%"
        )

        print(
            f"Whitespace tokens: "
            f"{whitespace_tokens:,}"
        )

        print(
            f"Whitespace percentage: "
            f"{whitespace_percentage:.2f}%"
        )

        print(
            f"Merged token percentage: "
            f"{metrics['merged_token_percentage']:.2f}%"
        )

        print("\nMOST FREQUENT TOKENS")

        for token_id, count in counts.most_common(20):

            print(
                f"{token_id:4d} | "
                f"{count:9,d} | "
                f"{display_token(tokenizer.vocab[token_id])}"
            )

    unseen_validation_ids = (
        set(split_counts["val"])
        - set(split_counts["train"])
    )

    unseen_occurrences = sum(
        split_counts["val"][token_id]
        for token_id in unseen_validation_ids
    )

    report["validation_ids_absent_from_train"] = {
        "unique_ids": len(unseen_validation_ids),
        "occurrences": unseen_occurrences,
        "percentage": (
            unseen_occurrences
            / report["splits"]["val"]["total_tokens"]
            * 100
        ),
        "ids": sorted(unseen_validation_ids)
    }

    print("\nVALIDATION COVERAGE")
    print("-" * 60)

    print(
        f"Validation IDs absent from training: "
        f"{len(unseen_validation_ids)}"
    )

    print(
        f"Occurrences of those IDs: "
        f"{unseen_occurrences:,}"
    )

    # Chart 1: Vocabulary token lengths.

    plt.figure(figsize=(10, 5))

    plt.bar(
        sorted(lengths),
        [lengths[k] for k in sorted(lengths)]
    )

    plt.xlabel("Token length in bytes")
    plt.ylabel("Vocabulary entries")
    plt.title("Sophos BPE Token Length Distribution")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "bpe_token_lengths.png",
        dpi=150
    )

    plt.close()

    # Chart 2: Most frequent training tokens.

    top = split_counts["train"].most_common(25)

    labels = [
        display_token(tokenizer.vocab[token_id])
        for token_id, _ in top
    ]

    values = [
        count for _, count in top
    ]

    plt.figure(figsize=(12, 8))

    plt.barh(
        labels[::-1],
        values[::-1]
    )

    plt.xlabel("Frequency")
    plt.title("Most Frequent Sophos BPE Tokens")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "bpe_token_frequency.png",
        dpi=150
    )

    plt.close()

    # Chart 3: Token frequency by rank.

    frequencies = sorted(
        split_counts["train"].values(),
        reverse=True
    )

    plt.figure(figsize=(10, 5))

    plt.loglog(
        range(1, len(frequencies) + 1),
        frequencies
    )

    plt.xlabel("Token frequency rank")
    plt.ylabel("Frequency")
    plt.title("Sophos BPE Token Frequency Distribution")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "bpe_frequency_rank.png",
        dpi=150
    )

    plt.close()

    report_path = (
        OUTPUT_DIR / "bpe_vocabulary_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nVOCABULARY ANALYSIS COMPLETED")

    print(f"Report: {report_path}")


if __name__ == "__main__":

    main()
