
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/instruction/processed"
OUTPUT = ROOT / "data/instruction/refined"

OUTPUT.mkdir(parents=True, exist_ok=True)

EDITORIAL_PATTERN = re.compile(
    r"\b(?:"
    r"translator.s note|"
    r"editor.s note|"
    r"bishop butler|"
    r"present edition|"
    r"present translation|"
    r"sceptical view|"
    r"manuscripts|"
    r"footnote|"
    r"bibliography|"
    r"commentators"
    r")\b"
    r"|_see_"
    r"|\bpp?\.\s*\d+",
    re.IGNORECASE
)


def rejection_reason(example):

    evidence = example.get("evidence", "")
    messages = example["messages"]

    if EDITORIAL_PATTERN.search(evidence):
        return "editorial_content"

    if example["task_type"] in {
        "extractive_qa", "multi_turn"
    }:

        answer = messages[1]["content"]

        answer = answer.removeprefix(
            "The passage states:"
        ).strip()

        if len(answer.split()) < 12:
            return "uninformative_answer"

    if evidence.endswith(
        (" as MM.", " Mr.", " Mrs.", " Dr.")
    ):
        return "incomplete_passage"

    if example["token_count"] > 512:
        return "sequence_too_long"

    return None


report = {}

for split in ["train", "val"]:

    with (SOURCE / f"{split}.jsonl").open(
        encoding="utf-8"
    ) as file:

        examples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    accepted = []
    rejected = Counter()

    for example in examples:

        reason = rejection_reason(example)

        if reason:
            rejected[reason] += 1
        else:
            accepted.append(example)

    with (OUTPUT / f"{split}.jsonl").open(
        "w", encoding="utf-8"
    ) as file:

        for example in accepted:

            file.write(
                json.dumps(
                    example,
                    ensure_ascii=False
                ) + "\n"
            )

    report[split] = {
        "original_examples": len(examples),
        "accepted_examples": len(accepted),
        "rejected_examples": sum(rejected.values()),
        "rejection_reasons": dict(rejected),
        "task_types": dict(
            Counter(
                item["task_type"]
                for item in accepted
            )
        )
    }

report_path = (
    ROOT / "data/instruction/metadata/"
    "refinement_report.json"
)

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(json.dumps(report, indent=4))
print("\nDATASET REFINEMENT COMPLETE")
