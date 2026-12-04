
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

CORPUS_PATH = (
    ROOT_DIR / "data" / "processed" / "corpus.jsonl"
)

with open(CORPUS_PATH, "r", encoding="utf-8") as file:

    for line in file:

        document = json.loads(line)

        print("\n" + "=" * 60)
        print(f"Title: {document['title']}")
        print(f"Author: {document['author']}")
        print(f"Words: {document['word_count']:,}")
        print("=" * 60)

        print("\nFIRST 500 CHARACTERS:\n")
        print(document["text"][:500])

        print("\nLAST 500 CHARACTERS:\n")
        print(document["text"][-500:])
