
import sys
import json
import inspect

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import SophosGPT
from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer

from src.instruction.formatting import (
    SYSTEM_PROMPT,
    SYSTEM_MARKER,
    CONTEXT_MARKER,
    USER_MARKER,
    ASSISTANT_MARKER
)

torch.set_num_threads(2)

DIRECTORY = (
    ROOT / "artifacts/models/sophos-instruct-v1"
)

checkpoint = torch.load(
    DIRECTORY / "model.pt",
    map_location="cpu",
    weights_only=True
)

signature = inspect.signature(
    SophosGPT.__init__
)

model = SophosGPT(**{
    key: value
    for key, value in checkpoint["model_config"].items()
    if key in signature.parameters
})

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

tokenizer = BPETokenizer.load(
    DIRECTORY / "tokenizer.json"
)


@torch.inference_mode()
def respond(question, context="", greedy=True):

    ids = [2]

    ids.extend(tokenizer.encode(
        SYSTEM_MARKER + SYSTEM_PROMPT + "\n\n"
    ))

    if context:

        ids.extend(tokenizer.encode(
            CONTEXT_MARKER + context.strip() + "\n\n"
        ))

    ids.extend(tokenizer.encode(
        USER_MARKER + question.strip() + "\n\n"
    ))

    ids.extend(tokenizer.encode(
        ASSISTANT_MARKER
    ))

    tokens = torch.tensor(
        [ids], dtype=torch.long
    )

    generated = []

    for _ in range(min(80, 512 - len(ids))):

        logits, _ = model(tokens)

        logits = logits[:, -1, :].float()
        logits[:, [0, 1, 2]] = float("-inf")

        if greedy:

            next_token = logits.argmax(
                dim=-1, keepdim=True
            )

        else:

            logits /= 0.3

            values, _ = torch.topk(logits, 10)

            logits[
                logits < values[:, -1:]
            ] = float("-inf")

            next_token = torch.multinomial(
                torch.softmax(logits, dim=-1),
                num_samples=1
            )

        token_id = next_token.item()

        if token_id == 3:
            break

        generated.append(token_id)

        tokens = torch.cat(
            [tokens, next_token], dim=1
        )

    return tokenizer.decode(generated).strip()


tests = [
    ("Hello", ""),
    ("Who are you?", ""),
    ("Who is Zeus?", ""),
    (
        "Who wrote this work?",
        "Source: Phaedo\nAuthor: Plato\n"
        "Passage: Socrates discusses the soul."
    ),
    (
        "What was Jason searching for?",
        "Source: Argonautica\n"
        "Author: Apollonius of Rhodes\n"
        "Passage: Jason searched for the Golden Fleece."
    )
]

results = []

for question, context in tests:

    torch.manual_seed(42)

    result = {
        "question": question,
        "context": context,
        "greedy": respond(question, context, True),
        "low_temperature": respond(
            question, context, False
        )
    }

    results.append(result)

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

path = (
    ROOT / "experiments/retrieval/"
    "generation_diagnostics.json"
)

path.parent.mkdir(
    parents=True, exist_ok=True
)

path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)
