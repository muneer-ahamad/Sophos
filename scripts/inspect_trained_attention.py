
import sys
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.inference.loader import load_gpt


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--text",
        default="Zeus was the king of the gods."
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    model, tokenizer, _ = load_gpt()

    token_ids = tokenizer.encode(args.text)

    token_ids = token_ids[-model.block_size:]

    if not token_ids:

        raise ValueError("Input text is empty")

    x = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    with torch.no_grad():

        logits, _, attention_maps = model(
            x,
            return_attention=True
        )

    output_dir = (
        ROOT_DIR /
        "experiments/gpt/sophos-gpt-character-v1/attention"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = []

    for token_id in token_ids:

        character = tokenizer.decode([token_id])

        if character == " ":

            character = "_"

        elif character == "\n":

            character = "\\n"

        labels.append(character)

    print("=" * 60)
    print("SOPHOS - TRAINED ATTENTION INSPECTION")
    print("=" * 60)

    print(f"Input: {args.text}")
    print(f"Tokens: {len(token_ids)}")

    for layer_index, layer_attention in enumerate(
        attention_maps
    ):

        heads = layer_attention[0].cpu()

        num_heads = heads.shape[0]

        print(
            f"\nLayer {layer_index + 1}: "
            f"{tuple(heads.shape)}"
        )

        fig, axes = plt.subplots(
            2, 2,
            figsize=(14, 12)
        )

        for head_index in range(num_heads):

            ax = axes.flat[head_index]

            weights = heads[head_index].numpy()

            image = ax.imshow(
                weights,
                cmap="viridis",
                vmin=0,
                vmax=1
            )

            ax.set_title(
                f"Head {head_index + 1}"
            )

            ax.set_xlabel("Key position")
            ax.set_ylabel("Query position")

            if len(labels) <= 40:

                ax.set_xticks(
                    range(len(labels)),
                    labels,
                    rotation=90,
                    fontsize=7
                )

                ax.set_yticks(
                    range(len(labels)),
                    labels,
                    fontsize=7
                )

            fig.colorbar(
                image,
                ax=ax,
                fraction=0.046
            )

            future_attention = torch.triu(
                heads[head_index],
                diagonal=1
            ).abs().max().item()

            assert future_attention == 0

            print(
                f"Head {head_index + 1}: "
                f"causality verified"
            )

        fig.suptitle(
            f"Sophos GPT - Layer {layer_index + 1}"
        )

        plt.tight_layout()

        filepath = (
            output_dir /
            f"layer_{layer_index + 1}.png"
        )

        plt.savefig(filepath, dpi=150)
        plt.close()

    print("\nATTENTION INSPECTION COMPLETED")
    print(f"Saved plots: {output_dir}")


if __name__ == "__main__":
    main()
