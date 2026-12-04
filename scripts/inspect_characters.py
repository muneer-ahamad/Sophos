
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    ROOT_DIR / "data" / "processed" / "corpus.jsonl"
)

characters = ["¬", "^", "|", "{", "}", "=", ">"]

with CORPUS_PATH.open("r", encoding="utf-8") as file:

    for line in file:

        doc = json.loads(line)
        text = doc["text"]

        print(f"\n{'=' * 50}")
        print(doc["title"])
        print("=" * 50)

        for char in characters:

            count = text.count(char)

            if count == 0:
                continue

            print(f"\nCharacter: {repr(char)}")
            print(f"Occurrences: {count}")

            start = 0

            # Display up to 3 examples
            for _ in range(min(count, 3)):

                index = text.find(char, start)

                if index == -1:
                    break

                context = text[
                    max(0, index - 60):index + 61
                ]

                print(repr(context))

                start = index + 1
