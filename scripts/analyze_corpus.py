
import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    ROOT_DIR / "data" / "processed" / "corpus.jsonl"
)

METADATA_DIR = ROOT_DIR / "data" / "metadata"

PLOTS_DIR = (
    ROOT_DIR / "experiments" / "corpus_analysis"
)

METADATA_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_corpus():

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def extract_words(text):

    return re.findall(
        r"[^\W\d_]+(?:['’][^\W\d_]+)*",
        text.lower()
    )


def analyze_documents(documents):

    records = []

    for doc in documents:

        text = doc["text"]
        words = extract_words(text)

        records.append({
            "id": doc["id"],
            "title": doc["title"],
            "author": doc["author"],
            "category": doc["category"],
            "characters": len(text),
            "words": len(text.split()),
            "unique_words": len(set(words)),
            "unique_characters": len(set(text)),
            "paragraphs": len(
                re.split(r"\n\s*\n", text)
            ),
            "average_word_length": (
                sum(map(len, words)) / len(words)
                if words else 0
            )
        })

    return pd.DataFrame(records)


def analyze_vocabulary(documents):

    char_counts = Counter()
    word_counts = Counter()
    word_lengths = Counter()

    for doc in documents:

        text = doc["text"]
        words = extract_words(text)

        char_counts.update(text)
        word_counts.update(words)
        word_lengths.update(map(len, words))

    return char_counts, word_counts, word_lengths


def save_bar_chart(
    data,
    title,
    xlabel,
    ylabel,
    filename,
    horizontal=False
):

    fig, ax = plt.subplots(figsize=(12, 6))

    if horizontal:
        data.sort_values().plot.barh(ax=ax)
    else:
        data.plot.bar(ax=ax)
        ax.tick_params(axis="x", rotation=45)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.grid(axis="x" if horizontal else "y",
            alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def generate_visualizations(
    df,
    char_counts,
    word_counts,
    word_lengths
):

    save_bar_chart(
        df.set_index("title")["words"],
        "Sophos Corpus - Words per Book",
        "Word Count",
        "Book",
        "book_distribution.png",
        horizontal=True
    )

    save_bar_chart(
        df.groupby("author")["words"].sum(),
        "Sophos Corpus - Author Distribution",
        "Word Count",
        "Author",
        "author_distribution.png",
        horizontal=True
    )

    save_bar_chart(
        df.groupby("category")["words"].sum(),
        "Sophos Corpus - Category Distribution",
        "Word Count",
        "Category",
        "category_distribution.png",
        horizontal=True
    )

    top_chars = pd.Series({
        repr(char): count
        for char, count in char_counts.most_common(30)
    })

    save_bar_chart(
        top_chars,
        "Top 30 Most Frequent Characters",
        "Character",
        "Frequency",
        "character_frequency.png"
    )

    top_words = pd.Series(
        dict(word_counts.most_common(30))
    )

    save_bar_chart(
        top_words,
        "Top 30 Most Frequent Words",
        "Frequency",
        "Word",
        "word_frequency.png",
        horizontal=True
    )

    lengths = pd.Series(
        dict(sorted(word_lengths.items()))
    )

    save_bar_chart(
        lengths,
        "Word Length Distribution",
        "Word Length",
        "Frequency",
        "word_length_distribution.png"
    )


def main():

    documents = load_corpus()

    if not documents:
        raise ValueError("Corpus is empty")

    df = analyze_documents(documents)

    char_counts, word_counts, word_lengths = (
        analyze_vocabulary(documents)
    )

    total_chars = int(df["characters"].sum())
    total_words = int(df["words"].sum())

    df["corpus_share_percent"] = (
        df["words"] / total_words * 100
    ).round(2)

    author_distribution = (
        df.groupby("author")["words"]
        .sum()
        .to_dict()
    )

    category_distribution = (
        df.groupby("category")["words"]
        .sum()
        .to_dict()
    )

    lexical_word_count = sum(word_counts.values())

    stats = {
        "total_documents": len(documents),
        "total_characters": total_chars,
        "total_words": total_words,
        "unique_characters": len(char_counts),
        "unique_words": len(word_counts),
        "lexical_word_count": lexical_word_count,
        "type_token_ratio": (
            len(word_counts) / lexical_word_count
            if lexical_word_count else 0
        ),
        "average_characters_per_word": (
            total_chars / total_words
        ),
        "character_level_token_count": total_chars,
        "character_level_vocabulary_size": (
            len(char_counts)
        ),
        "estimated_subword_tokens": {
            "lower_estimate": total_chars // 5,
            "upper_estimate": total_chars // 3
        },
        "author_distribution": {
            key: int(value)
            for key, value in author_distribution.items()
        },
        "category_distribution": {
            key: int(value)
            for key, value in category_distribution.items()
        },
        "most_frequent_characters": [
            {
                "character": char,
                "count": count
            }
            for char, count in char_counts.most_common(30)
        ],
        "most_frequent_words": [
            {
                "word": word,
                "count": count
            }
            for word, count in word_counts.most_common(30)
        ]
    }

    df.to_csv(
        METADATA_DIR / "document_statistics.csv",
        index=False
    )

    with open(
        METADATA_DIR / "corpus_statistics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            stats,
            file,
            indent=4,
            ensure_ascii=False
        )

    generate_visualizations(
        df,
        char_counts,
        word_counts,
        word_lengths
    )

    print("=" * 60)
    print("SOPHOS - CORPUS EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print(f"Total documents: {len(documents)}")
    print(f"Total characters: {total_chars:,}")
    print(f"Total words: {total_words:,}")
    print(f"Unique characters: {len(char_counts):,}")
    print(f"Unique words: {len(word_counts):,}")
    print(
        f"Type-token ratio: "
        f"{stats['type_token_ratio']:.4f}"
    )

    print("\nDOCUMENT DISTRIBUTION")
    print("-" * 60)

    print(
        df[
            [
                "title",
                "words",
                "unique_words",
                "corpus_share_percent"
            ]
        ].to_string(index=False)
    )

    print("\nAUTHOR DISTRIBUTION")
    print("-" * 60)

    for author, count in author_distribution.items():
        print(f"{author}: {count:,} words")

    print("\nCATEGORY DISTRIBUTION")
    print("-" * 60)

    for category, count in category_distribution.items():

        percentage = count / total_words * 100

        print(
            f"{category}: "
            f"{count:,} words ({percentage:.2f}%)"
        )

    print("\nTOP 20 WORDS")
    print("-" * 60)

    for word, count in word_counts.most_common(20):
        print(f"{word}: {count:,}")

    print("\nCHARACTER VOCABULARY")
    print("-" * 60)

    print(repr("".join(sorted(char_counts))))

    print("\nAnalysis completed successfully.")
    print(f"Statistics: {METADATA_DIR}")
    print(f"Visualizations: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
