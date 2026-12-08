
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data/v2/processed/train.jsonl"

documents = [
    json.loads(line)
    for line in path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

print("Training documents:", len(documents))

print("\nDOCUMENT SCHEMA")
print("=" * 70)
print(list(documents[0].keys()))

print("\nAVAILABLE DOCUMENTS")
print("=" * 70)

for doc in documents:
    print(
        f"{doc.get('id', 'unknown'):40s} | "
        f"{doc.get('category', 'unknown'):15s} | "
        f"{doc.get('words', len(doc['text'].split())):,} words"
    )

print("\nSAMPLE SOURCE TEXT")
print("=" * 70)
print(documents[0]["text"][:2500])
