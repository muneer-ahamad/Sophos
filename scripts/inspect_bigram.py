
import torch

from generate_bigram import load_model


@torch.no_grad()
def main():

    model, tokenizer, checkpoint = load_model()

    characters = [
        "Z", "q", "t", "h",
        "a", "e", " ", "."
    ]

    print("=" * 60)
    print("SOPHOS - BIGRAM PROBABILITY INSPECTION")
    print("=" * 60)

    print(
        f"Checkpoint iteration: "
        f"{checkpoint['iteration']}"
    )

    for character in characters:

        token_id = tokenizer.encode(
            character
        )[0]

        context = torch.tensor(
            [[token_id]],
            dtype=torch.long
        )

        logits, _ = model(context)

        probabilities = torch.softmax(
            logits[0, -1],
            dim=-1
        )

        values, indices = torch.topk(
            probabilities,
            k=10
        )

        print(f"\nCurrent token: {repr(character)}")
        print("-" * 40)

        for probability, index in zip(
            values,
            indices
        ):

            token = tokenizer.itos[
                index.item()
            ]

            percentage = (
                probability.item() * 100
            )

            bar = "#" * int(percentage / 2)

            print(
                f"{repr(token):10} "
                f"{percentage:7.3f}% "
                f"{bar}"
            )


if __name__ == "__main__":
    main()
